#[cfg(feature = "gpu")]
use airt_compute::{cpu_matvec, cpu_rmsnorm, WgpuEngine};
use airt_engine::device::{self, Device};
use airt_engine::sample::{Sampler, Sampling};
use airt_kv::{KvConfig, PagedKvPool};
use airt_protocol::{read_message, write_message, DeviceInfo, Request, Response, RuntimeStats, SessionId, SimTimes};
use airt_sandbox::{AuditLog, Capability, HardenedBrowserSpec, SessionPolicy};
use std::collections::HashMap;
use std::io::BufReader;
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Instant;

mod llm;
use llm::{Chain, Llm, Sim};

/// Tokens in one cache block.
const TOKENS_PER_BLOCK: usize = 16;
/// Cache blocks per superblock in the pool (`PagedKvPool::set_superblocks`): a session's blocks
/// in one superblock keep each layer's positions contiguous, which attention on several threads
/// needs (16-position runs made it 12-21% slower on the M3 at 4 threads). 16 blocks are 256
/// positions; a 32-bit build takes 4, so no superblock needs more than a few tens of MiB of
/// contiguous address space.
const SUPERBLOCK_RUN: usize = if cfg!(target_pointer_width = "32") { 4 } else { 16 };

struct Session {
    model: String,
    /// The session's tokens and the cache blocks behind them.
    chain: Chain,
    policy: SessionPolicy,
}

struct RuntimeState {
    next_session_id: SessionId,
    sessions: HashMap<SessionId, Session>,
    kv: PagedKvPool,
    /// The loaded model, if any. Without one, sessions only keep token and block bookkeeping.
    llm: Option<Llm>,
    ram_blocks: usize,
    /// `AIRT_KV_RAM_MIB`: the cache's RAM in bytes; when set, a loaded model's
    /// block count comes from it, so a smaller cache format holds more tokens.
    kv_ram_bytes: Option<usize>,
    swap_path: PathBuf,
    audit: AuditLog,
    /// The simulated device (`AIRT_DEVICE`, or the `device` request), also in `llm.sim`.
    sim: Option<Sim>,
    /// `AIRT_DEVICE_THREADS`: the simulated device's threads (default: all its cores).
    sim_threads: Option<usize>,
    #[cfg(feature = "gpu")]
    gpu: Option<WgpuEngine>,
}

impl RuntimeState {
    fn handle(&mut self, req: Request, emit: &mut dyn FnMut(&Response)) -> Response {
        match req {
            Request::Ping => Response::Pong {
                version: env!("CARGO_PKG_VERSION").to_string(),
            },
            Request::Stats => {
                let s = self.kv.stats();
                #[cfg(feature = "gpu")]
                let gpu_adapter = self
                    .gpu
                    .as_ref()
                    .map(|g| format!("{} ({})", g.adapter_name(), g.backend_name()))
                    .unwrap_or_else(|| "none (CPU fallback)".to_string());
                #[cfg(not(feature = "gpu"))]
                let gpu_adapter = "headless CPU mode (no-gpu build)".to_string();
                Response::Stats(RuntimeStats {
                    active_sessions: self.sessions.len(),
                    total_blocks: s.total_blocks,
                    ram_blocks_used: s.ram_blocks_used,
                    ram_blocks_capacity: s.ram_blocks_capacity,
                    ssd_blocks_swapped: s.ssd_blocks_swapped,
                    prefix_cache_hits: s.prefix_cache_hits,
                    cow_forks: s.cow_forks,
                    ssd_evictions: s.ssd_evictions,
                    ssd_reloads: s.ssd_reloads,
                    gpu_adapter,
                    model: self.llm.as_ref().map(|l| l.model.cfg.name.clone()).unwrap_or_else(|| "none".into()),
                    device: self.sim.as_ref().map_or("none", |s| s.dev.name).to_string(),
                })
            }
            Request::CreateSession { model, system_tokens } => {
                let id = self.next_session_id;
                self.next_session_id += 1;
                let mut chain = Chain::default();
                let hits = match self.llm.as_mut() {
                    // With a model loaded the tokens run through it, or share blocks already computed.
                    Some(llm) => {
                        llm.plan(&self.kv, &chain, system_tokens.len());
                        let grown = llm.extend(&mut self.kv, &mut chain, &system_tokens, false);
                        Llm::unpin(&mut self.kv, &chain);
                        grown.map(|g| g.reused / TOKENS_PER_BLOCK)
                    }
                    None => reserve_blocks(&mut self.kv, &mut chain, &system_tokens),
                };
                match hits {
                    Ok(prefix_cache_hits) => {
                        let blocks_allocated = chain.blocks.len();
                        self.sessions.insert(id, Session { model, chain, policy: SessionPolicy::default() });
                        Response::SessionCreated { session_id: id, blocks_allocated, prefix_cache_hits }
                    }
                    Err(message) => {
                        for bid in chain.blocks {
                            self.kv.release_block(bid);
                        }
                        Response::Error { message }
                    }
                }
            }
            Request::ForkSession { parent_id } => {
                let Some(parent) = self.sessions.get(&parent_id) else {
                    return Response::Error {
                        message: format!("session {parent_id} not found"),
                    };
                };
                let mut chain = parent.chain.clone();
                let parent_policy = parent.policy.clone();
                let model = parent.model.clone();

                chain.blocks = match self.kv.fork_blocks(&chain.blocks) {
                    Ok(b) => b,
                    Err(e) => return Response::Error { message: e.to_string() },
                };
                let id = self.next_session_id;
                self.next_session_id += 1;
                let shared_blocks = chain.blocks.len();

                self.sessions.insert(id, Session { model, chain, policy: parent_policy });
                Response::SessionForked {
                    session_id: id,
                    parent_id,
                    shared_blocks,
                }
            }
            Request::CloseSession { session_id } => {
                let Some(sess) = self.sessions.remove(&session_id) else {
                    return Response::Error {
                        message: format!("session {session_id} not found"),
                    };
                };
                let blocks_released = sess.chain.blocks.len();
                for bid in sess.chain.blocks {
                    self.kv.release_block(bid);
                }
                Response::SessionClosed { session_id, blocks_released }
            }
            Request::AppendTokens { session_id, tokens } => {
                let tpb = self.kv.config().tokens_per_block;
                let Some(sess) = self.sessions.get_mut(&session_id) else {
                    return Response::Error {
                        message: format!("session {session_id} not found"),
                    };
                };
                if let Some(llm) = self.llm.as_mut() {
                    let grown = Llm::pin(&mut self.kv, &sess.chain).and_then(|()| {
                        llm.plan(&self.kv, &sess.chain, tokens.len());
                        llm.extend(&mut self.kv, &mut sess.chain, &tokens, false)
                    });
                    Llm::unpin(&mut self.kv, &sess.chain);
                    if let Err(message) = grown {
                        return Response::Error { message };
                    }
                } else {
                    // If tail block is shared (CoW), privatize it before mutating.
                    if let Some(last_id) = sess.chain.blocks.last().copied() {
                        if !sess.chain.tokens.len().is_multiple_of(tpb) {
                            match self.kv.ensure_writable(last_id) {
                                Ok(priv_id) => *sess.chain.blocks.last_mut().unwrap() = priv_id,
                                Err(e) => return Response::Error { message: e.to_string() },
                            }
                        }
                    }
                    let old_blocks = sess.chain.blocks.len();
                    sess.chain.tokens.extend(tokens);
                    let needed_blocks = sess.chain.tokens.len().div_ceil(tpb);
                    for _ in old_blocks..needed_blocks {
                        match self.kv.alloc_block(None) {
                            Ok(bid) => sess.chain.blocks.push(bid),
                            Err(e) => return Response::Error { message: e.to_string() },
                        }
                    }
                }
                Response::TokensAppended {
                    session_id,
                    total_tokens: sess.chain.tokens.len(),
                    total_blocks: sess.chain.blocks.len(),
                }
            }
            Request::EvictSession { session_id } => {
                let Some(sess) = self.sessions.get(&session_id) else {
                    return Response::Error {
                        message: format!("session {session_id} not found"),
                    };
                };
                let block_ids = sess.chain.blocks.clone();
                let mut moved = 0;
                for bid in block_ids {
                    match self.kv.evict_block_to_ssd(bid) {
                        Ok(true) => moved += 1,
                        Ok(false) => {}
                        Err(e) => return Response::Error { message: e.to_string() },
                    }
                }
                Response::SessionEvicted {
                    session_id,
                    blocks_moved_to_ssd: moved,
                }
            }
            Request::GenerateStream { session_id, max_tokens } => {
                let Some(llm) = self.llm.as_mut() else {
                    return Response::Error { message: NO_MODEL.to_string() };
                };
                let Some(sess) = self.sessions.get_mut(&session_id) else {
                    return Response::Error {
                        message: format!("session {session_id} not found"),
                    };
                };
                // Pinning reloads any evicted blocks; then continue greedily from the session's tokens.
                let mut sampler = Sampler::new(0.0, 1.0, 0);
                let result = Llm::pin(&mut self.kv, &sess.chain)
                    .map(|()| llm.plan(&self.kv, &sess.chain, max_tokens as usize))
                    .and_then(|()| llm.refresh_logits(&mut self.kv, &mut sess.chain))
                    .and_then(|()| llm.generate(&mut self.kv, &mut sess.chain, max_tokens as usize, &mut sampler, &[], None, &mut |_| {}));
                Llm::unpin(&mut self.kv, &sess.chain);
                match result {
                    Ok((tokens, text, _)) => Response::Generated { session_id, tokens, text },
                    Err(message) => Response::Error { message },
                }
            }
            Request::LoadModel { path } => {
                if !self.sessions.is_empty() {
                    return Response::Error {
                        message: format!("{} session(s) are open; close them before loading a model (the cache blocks are sized for the model)", self.sessions.len()),
                    };
                }
                let started = Instant::now();
                let mut llm = match Llm::load(&path) {
                    Ok(l) => l,
                    Err(message) => return Response::Error { message },
                };
                let block_bytes = llm.block_bytes(TOKENS_PER_BLOCK);
                // AIRT_KV_RAM_MIB counts the pads too: a block takes its bytes plus a pad per position and layer in RAM.
                let pad = kv_row_pad(llm.model.kv.slot_bytes());
                let ram_block_bytes = block_bytes + TOKENS_PER_BLOCK * llm.model.cfg.n_layer * pad;
                let max_ram_blocks = self.kv_ram_bytes.map_or(self.ram_blocks, |b| (b / ram_block_bytes).max(4));
                self.kv = match PagedKvPool::new(KvConfig {
                    tokens_per_block: TOKENS_PER_BLOCK,
                    block_bytes,
                    max_ram_blocks,
                    swap_path: self.swap_path.clone(),
                }) {
                    Ok(mut kv) => {
                        kv.set_superblocks(llm.model.cfg.n_layer, SUPERBLOCK_RUN);
                        kv.set_colouring(kv_colouring());
                        kv.set_row_pad(TOKENS_PER_BLOCK, pad);
                        kv
                    }
                    Err(e) => return Response::Error { message: e.to_string() },
                };
                let c = &llm.model.cfg;
                let resp = Response::ModelLoaded {
                    name: c.name.clone(),
                    arch: c.arch.clone(),
                    layers: c.n_layer,
                    width: c.n_embd,
                    vocab: c.n_vocab,
                    file_mib: llm.model.file_bytes() >> 20,
                    kv_bytes_per_token: llm.model.kv_bytes_per_token(),
                    block_bytes,
                    load_ms: started.elapsed().as_millis() as u64,
                };
                llm.sim = with_pool_layout(self.sim.clone(), &self.kv);
                self.llm = Some(llm);
                resp
            }
            Request::Tokenize { text } => match self.llm.as_ref() {
                Some(llm) => Response::Tokens { tokens: llm.tok.encode(&text, true) },
                None => Response::Error { message: NO_MODEL.to_string() },
            },
            Request::Chat { session_id, prompt, system, max_tokens, temperature, top_p, seed, raw, top_k, min_p, repeat_penalty, stop, json_schema } => {
                let Some(llm) = self.llm.as_mut() else {
                    return Response::Error { message: NO_MODEL.to_string() };
                };
                let (id, is_new) = match session_id {
                    Some(id) if self.sessions.contains_key(&id) => (id, false),
                    Some(id) => return Response::Error { message: format!("session {id} not found") },
                    None => {
                        let id = self.next_session_id;
                        self.next_session_id += 1;
                        let model = llm.model.cfg.name.clone();
                        self.sessions.insert(id, Session { model, chain: Chain::default(), policy: SessionPolicy::default() });
                        (id, true)
                    }
                };
                let sess = self.sessions.get_mut(&id).unwrap();
                let text = if raw { prompt } else { llm.chat_text(&sess.chain, system.as_deref(), &prompt) };
                let tokens = llm.tok.encode(&text, true);
                let sampling = Sampling { temperature, top_p, top_k: top_k as usize, min_p, repeat_penalty, seed: seed as u32, ..Sampling::default() };
                if let Err(e) = sampling.check() {
                    return Response::Error { message: e.to_string() };
                }
                let mut sampler = Sampler::with(sampling);
                let mut matcher = match json_schema.as_deref().map(|s| llm.json_matcher(s)).transpose() {
                    Ok(m) => m,
                    Err(message) => return Response::Error { message },
                };

                let kv = &mut self.kv;
                let chain = &mut sess.chain;
                let turn = (|| {
                    if tokens.is_empty() {
                        return Err("the prompt is empty".to_string());
                    }
                    Llm::pin(kv, chain)?;
                    llm.plan(kv, chain, tokens.len() + max_tokens as usize);
                    let sim_start = llm.sim_seconds;
                    let prefill = Instant::now();
                    let grown = llm.extend(kv, chain, &tokens, true)?;
                    let prefill_s = prefill.elapsed().as_secs_f64();
                    let prefill_ms = (prefill_s * 1e3) as u64;
                    let sim_prefill = llm.sim_seconds;
                    let prefill_profile = llm.take_profile();
                    let generating = Instant::now();
                    let stops: Vec<&str> = stop.iter().map(String::as_str).filter(|s| !s.is_empty()).collect();
                    let (out, reply, stop) = llm.generate(kv, chain, max_tokens as usize, &mut sampler, &stops, matcher.as_mut(), &mut |piece| {
                        emit(&Response::Token { text: piece.to_string() })
                    })?;
                    let secs = generating.elapsed().as_secs_f32();
                    // AIRT_PROFILE: the turn's exact times and its phases, on stderr.
                    if let Some(generate_profile) = llm.take_profile() {
                        eprintln!(
                            "airtd profile: session {id}, prompt {} tokens ({} reused) in {:.3} ms, {} generated in {:.3} ms",
                            tokens.len(), grown.reused, prefill_s * 1e3, out.len(), generating.elapsed().as_secs_f64() * 1e3
                        );
                        eprintln!("airtd profile prompt: {}", prefill_profile.unwrap_or_default());
                        eprintln!("airtd profile generate: {generate_profile}");
                        // Where the chain's blocks are: RAM slots, and for layer 0 how many block
                        // boundaries continue at the next address (a contiguous run) and how many jump.
                        let slots: Vec<Option<usize>> = chain.blocks.iter().map(|&b| kv.ram_slot_of(b)).collect();
                        let piece = kv.row_stride() * kv.row_shape().0;
                        let bases: Vec<Option<usize>> = slots.iter().map(|s| s.map(|s| kv.ram_slot_ptr(s).0 as usize)).collect();
                        let (mut cont, mut jump) = (0, 0);
                        for w in bases.windows(2) {
                            match (w[0], w[1]) {
                                (Some(a), Some(b)) if b == a + piece => cont += 1,
                                _ => jump += 1,
                            }
                        }
                        let (_, pad) = kv.row_shape();
                        eprintln!(
                            "airtd profile placement: slots {slots:?}; layer-0 block boundaries contiguous {cont}, jumping {jump}; position stride {} bytes (slot {} + pad {pad})",
                            llm.model.kv.slot_bytes() + pad, llm.model.kv.slot_bytes()
                        );
                    }
                    let sim = llm.sim.as_ref().map(|s| SimTimes {
                        device: s.dev.name.to_string(),
                        about: s.dev.about.to_string(),
                        calibrated: s.dev.calibrated,
                        threads: s.threads,
                        prefill_ms: (sim_prefill - sim_start) * 1e3,
                        generate_ms: (llm.sim_seconds - sim_prefill) * 1e3,
                    });
                    Ok(Response::ChatDone {
                        session_id: id,
                        prompt_tokens: tokens.len(),
                        reused_tokens: grown.reused,
                        generated_tokens: out.len(),
                        total_tokens: chain.tokens.len(),
                        stop: stop.to_string(),
                        prefill_ms,
                        generate_ms: (secs * 1e3) as u64,
                        tokens_per_second: if secs > 0.0 { out.len() as f32 / secs } else { 0.0 },
                        text: reply,
                        sim,
                    })
                })();
                Llm::unpin(&mut self.kv, &sess.chain);
                match turn {
                    Ok(done) => done,
                    Err(message) => {
                        // A session made for this request and left empty is of no use to anyone.
                        if is_new && self.sessions.get(&id).is_some_and(|s| s.chain.tokens.is_empty()) {
                            if let Some(s) = self.sessions.remove(&id) {
                                for bid in s.chain.blocks {
                                    self.kv.release_block(bid);
                                }
                            }
                        }
                        Response::Error { message }
                    }
                }
            }
            Request::Device { name } => {
                if let Some(name) = name {
                    match sim_device(&name, self.sim_threads) {
                        Ok(sim) => self.set_sim(sim),
                        Err(message) => return Response::Error { message },
                    }
                }
                Response::Device {
                    current: self.sim.as_ref().map(|s| device_info(&s.dev, s.threads)),
                    presets: device::presets().iter().map(|d| device_info(d, sim_threads(d, self.sim_threads))).collect(),
                }
            }
            Request::GrantBrowserDomains { session_id, domains } => {
                let Some(sess) = self.sessions.get_mut(&session_id) else {
                    return Response::Error {
                        message: format!("session {session_id} not found"),
                    };
                };
                sess.policy.grant(Capability::BrowserNavigate {
                    allowed_domains: domains.clone(),
                });
                let _ = self.audit.record(
                    session_id,
                    "grant_browser_domains",
                    &domains.join(","),
                    true,
                    "granted",
                );
                Response::CapabilityGranted {
                    session_id,
                    domains,
                }
            }
            Request::BrowserNavigate { session_id, url } => {
                let Some(sess) = self.sessions.get(&session_id) else {
                    return Response::Error {
                        message: format!("session {session_id} not found"),
                    };
                };
                match sess.policy.check_browser_url(&url) {
                    Ok(host) => {
                        let spec = HardenedBrowserSpec {
                            chromium_bin: PathBuf::from("/usr/bin/chromium"),
                            session_profile_dir: PathBuf::from(format!(
                                "/tmp/airt-browser-{session_id}"
                            )),
                            max_memory_mb: 512,
                            egress_proxy: None,
                        };
                        let sandbox_mode = if cfg!(target_os = "macos") {
                            "macos-seatbelt + chromium-pipe".to_string()
                        } else {
                            "linux-bwrap-namespaces + chromium-pipe".to_string()
                        };
                        let _ = self.audit.record(
                            session_id,
                            "browser_navigate",
                            &url,
                            true,
                            &sandbox_mode,
                        );
                        Response::BrowserNavigated {
                            session_id,
                            host,
                            sandbox_mode,
                            chromium_flags: spec.chromium_args(),
                        }
                    }
                    Err(e) => {
                        let msg = e.to_string();
                        let _ = self.audit.record(
                            session_id,
                            "browser_navigate",
                            &url,
                            false,
                            &msg,
                        );
                        Response::Error { message: msg }
                    }
                }
            }
            Request::GpuCheck => {
                #[cfg(not(feature = "gpu"))]
                {
                    Response::GpuInfo {
                        adapter: "CPU (headless ISO build)".to_string(),
                        backend: "CPU".to_string(),
                        matmul_verified: true,
                        rmsnorm_verified: true,
                    }
                }
                #[cfg(feature = "gpu")]
                {
                let Some(gpu) = &self.gpu else {
                    return Response::Error {
                        message: "no GPU adapter initialized".to_string(),
                    };
                };
                let a = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
                let x = [10.0f32, 20.0, 30.0];
                let mv_ok = gpu
                    .matvec(&a, &x, 2, 3)
                    .map(|g| {
                        let c = cpu_matvec(&a, &x, 2, 3);
                        g.iter().zip(c.iter()).all(|(a, b)| (a - b).abs() < 1e-4)
                    })
                    .unwrap_or(false);

                let rx = [1.0f32, -2.0, 3.0, -4.0];
                let rw = [0.5f32, 1.0, 1.5, 2.0];
                let rn_ok = gpu
                    .rmsnorm(&rx, &rw, 1e-5)
                    .map(|g| {
                        let c = cpu_rmsnorm(&rx, &rw, 1e-5);
                        g.iter().zip(c.iter()).all(|(a, b)| (a - b).abs() < 1e-4)
                    })
                    .unwrap_or(false);

                Response::GpuInfo {
                    adapter: gpu.adapter_name().to_string(),
                    backend: gpu.backend_name().to_string(),
                    matmul_verified: mv_ok,
                    rmsnorm_verified: rn_ok,
                }
                }
            }
        }
    }
}

impl RuntimeState {
    fn set_sim(&mut self, sim: Option<Sim>) {
        if let Some(llm) = self.llm.as_mut() {
            llm.sim = with_pool_layout(sim.clone(), &self.kv);
        }
        self.sim = sim;
    }
}

/// The simulated device predicting for the pool's cache layout (its pad after each position's slot).
fn with_pool_layout(sim: Option<Sim>, kv: &PagedKvPool) -> Option<Sim> {
    sim.map(|mut s| {
        s.dev.kv_row_pad = kv.row_shape().1;
        s
    })
}

/// Threads `dev` is simulated with: `wanted` (at most its hardware threads), else all its cores.
fn sim_threads(dev: &Device, wanted: Option<usize>) -> usize {
    wanted.map_or(dev.cores, |t| t.clamp(1, dev.cores * dev.smt.max(1)))
}

/// The preset `name` as a simulated device; "none", "off" or nothing: no device.
fn sim_device(name: &str, threads: Option<usize>) -> Result<Option<Sim>, String> {
    if matches!(name, "" | "none" | "off") {
        return Ok(None);
    }
    match device::preset(name) {
        Some(dev) => Ok(Some(Sim { threads: sim_threads(&dev, threads), dev })),
        None => {
            let names: Vec<&str> = device::presets().iter().map(|d| d.name).collect();
            Err(format!("no device {name}; presets: {} (or none)", names.join(", ")))
        }
    }
}

fn device_info(dev: &Device, threads: usize) -> DeviceInfo {
    DeviceInfo { name: dev.name.into(), about: dev.about.into(), calibrated: dev.calibrated, threads }
}

/// "pi5 (Raspberry Pi 5: ..., 4 threads; estimate, not calibrated)", for the log.
fn describe(sim: &Sim) -> String {
    let how = if sim.dev.calibrated { "calibrated" } else { "estimate, not calibrated" };
    format!("{} ({}, {} threads; {how})", sim.dev.name, sim.dev.about, sim.threads)
}

/// Whether the cache pool starts each superblock at a different offset in its buffer
/// (`PagedKvPool::set_colouring`): off unless `AIRT_KV_COLOUR=1`. With superblocks the offset
/// made attention slower on the M3 (Qwen3, 4 threads: 3.35-3.39 ms per token in a superblock
/// starting 128 bytes in, 3.06-3.19 at offset 0 or with colouring off).
fn kv_colouring() -> bool {
    std::env::var("AIRT_KV_COLOUR").is_ok_and(|v| v == "1")
}

/// Unused bytes after each position's slot in the cache pool (`PagedKvPool::set_row_pad`), so
/// that one layer's positions are not a power of two apart. `AIRT_KV_PAD=N` sets it (bytes, 0
/// for none); by default 128 on x86_64 when a slot is a multiple of 4 KiB, else none. With
/// such a slot every position of a head falls on the same few L1 sets of the i7-7567U (all 64
/// sets repeat every 4 KiB): Qwen3's attention took 9.8-10.0 ms per token at 2 threads in the
/// engine with an 8 KiB stride, 8.1-8.2 with 128 bytes more (truth9). On the M3 the pad costs
/// instead (COST-MODEL.md), and SmolLM2's 1536-byte slots gain nothing from it.
fn kv_row_pad(slot_bytes: usize) -> usize {
    match std::env::var("AIRT_KV_PAD").ok().and_then(|v| v.parse().ok()) {
        Some(pad) => pad,
        None if cfg!(target_arch = "x86_64") && slot_bytes.is_multiple_of(4096) => 128,
        None => 0,
    }
}

const NO_MODEL: &str = "no model is loaded; run `airt-cli load /path/to/model.gguf` first";

/// Without a model: give `tokens` their cache blocks (sharing full blocks by prefix hash)
/// without computing anything. Returns how many blocks were shared.
fn reserve_blocks(kv: &mut PagedKvPool, chain: &mut Chain, tokens: &[airt_kv::TokenId]) -> Result<usize, String> {
    let tpb = kv.config().tokens_per_block;
    let mut hits = 0;
    for chunk in tokens.chunks(tpb) {
        if chunk.len() == tpb {
            chain.rolling_hash = PagedKvPool::hash_prefix(chain.rolling_hash, chunk);
            if let Some(existing) = kv.lookup_or_reuse_prefix(chain.rolling_hash) {
                chain.blocks.push(existing);
                hits += 1;
            } else {
                let bid = kv.alloc_block(None).map_err(|e| e.to_string())?;
                let _ = kv.register_prefix(bid, chain.rolling_hash, chunk.len());
                chain.blocks.push(bid);
            }
        } else {
            chain.blocks.push(kv.alloc_block(None).map_err(|e| e.to_string())?);
        }
        chain.tokens.extend_from_slice(chunk);
    }
    Ok(hits)
}

fn handle_client(stream: UnixStream, state: Arc<Mutex<RuntimeState>>) {
    let mut writer = match stream.try_clone() {
        Ok(s) => s,
        Err(_) => return,
    };
    let mut reader = BufReader::new(stream);
    while let Ok(req) = read_message::<_, Request>(&mut reader) {
        // Streamed frames (a reply's text) go out while the request runs; a client that
        // went away only loses them, the request still finishes.
        let mut stream_ok = true;
        let resp = {
            let mut guard = state.lock().unwrap();
            guard.handle(req, &mut |frame| {
                if stream_ok && write_message(&mut writer, frame).is_err() {
                    stream_ok = false;
                }
            })
        };
        if !stream_ok || write_message(&mut writer, &resp).is_err() {
            break;
        }
    }
}

fn main() {
    let socket_path = std::env::var("AIRT_SOCKET").unwrap_or_else(|_| "/tmp/airtd.sock".into());
    let swap_path = PathBuf::from(
        std::env::var("AIRT_SWAP").unwrap_or_else(|_| "/tmp/airtd_kv.swap".into()),
    );
    let ram_blocks: usize = std::env::var("AIRT_RAM_BLOCKS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(64);
    let kv_ram_bytes = std::env::var("AIRT_KV_RAM_MIB").ok().and_then(|v| v.parse::<usize>().ok()).map(|mib| mib << 20);

    let _ = std::fs::remove_file(&socket_path);

    let mut kv = PagedKvPool::new(KvConfig {
        tokens_per_block: TOKENS_PER_BLOCK,
        block_bytes: 64 * 1024, // 64 KiB per block until a model is loaded, then sized for it
        max_ram_blocks: ram_blocks,
        swap_path: swap_path.clone(),
    })
    .expect("failed to initialize PagedKvPool");
    kv.set_colouring(kv_colouring());

    #[cfg(feature = "gpu")]
    let gpu = match WgpuEngine::init() {
        Ok(g) => {
            println!("airtd: GPU ready -> {} ({})", g.adapter_name(), g.backend_name());
            Some(g)
        }
        Err(e) => {
            eprintln!("airtd: GPU init skipped ({e}), running without GPU");
            None
        }
    };

    let audit_path = PathBuf::from(
        std::env::var("AIRT_AUDIT_LOG").unwrap_or_else(|_| "/tmp/airtd_audit.jsonl".into()),
    );
    // AIRT_DEVICE: a device to simulate (`airt-cli device`), AIRT_DEVICE_THREADS its threads.
    let sim_threads = std::env::var("AIRT_DEVICE_THREADS").ok().and_then(|v| match v.parse::<usize>() {
        Ok(n) if n > 0 => Some(n),
        _ => {
            eprintln!("airtd: AIRT_DEVICE_THREADS={v} is not a positive number; the device uses all its cores");
            None
        }
    });
    let sim = match sim_device(&std::env::var("AIRT_DEVICE").unwrap_or_default(), sim_threads) {
        Ok(sim) => sim,
        Err(message) => {
            eprintln!("airtd: AIRT_DEVICE: {message}; simulating no device");
            None
        }
    };
    if let Some(s) = &sim {
        println!("airtd: simulating {}", describe(s));
    }
    let mut runtime = RuntimeState {
        next_session_id: 1,
        sessions: HashMap::new(),
        kv,
        llm: None,
        ram_blocks,
        kv_ram_bytes,
        swap_path: swap_path.clone(),
        audit: AuditLog::new(audit_path),
        sim,
        sim_threads,
        #[cfg(feature = "gpu")]
        gpu,
    };

    // AIRT_MODEL: a GGUF file to load at start (the same as `airt-cli load`).
    if let Ok(path) = std::env::var("AIRT_MODEL") {
        match runtime.handle(Request::LoadModel { path: path.clone() }, &mut |_| {}) {
            Response::ModelLoaded { name, file_mib, load_ms, .. } => {
                let (threads, kernel, cache, chat) = runtime.llm.as_ref().map_or((1, "?".to_string(), "?".to_string(), "?".to_string()), |l| {
                    (l.threads(), l.model.kernel.to_string(), l.model.kv.format.to_string(), format!("{:?}", l.format()))
                });
                println!("airtd: model {name} loaded from {path} ({file_mib} MiB, {load_ms} ms; {kernel} kernel, {threads} threads, {cache} cache, chat format {chat})")
            }
            Response::Error { message } => eprintln!("airtd: {message}"),
            _ => {}
        }
    }
    let state = Arc::new(Mutex::new(runtime));

    let listener = UnixListener::bind(&socket_path).expect("failed to bind Unix socket");
    println!(
        "airtd v{} listening on {} (ram_blocks={}, swap={})",
        env!("CARGO_PKG_VERSION"),
        socket_path,
        ram_blocks,
        swap_path.display()
    );

    for incoming in listener.incoming() {
        if let Ok(stream) = incoming {
            let st = Arc::clone(&state);
            std::thread::spawn(move || handle_client(stream, st));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use airt_engine::infer::Logits;

    /// A daemon's state with nothing loaded, its cache files in a directory of its own.
    fn state(tag: &str) -> RuntimeState {
        let dir = std::env::temp_dir().join(format!("airtd-test-{tag}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let swap_path = dir.join("kv.swap");
        RuntimeState {
            next_session_id: 1,
            sessions: HashMap::new(),
            kv: PagedKvPool::new(KvConfig { tokens_per_block: TOKENS_PER_BLOCK, block_bytes: 64 * 1024, max_ram_blocks: 64, swap_path: swap_path.clone() }).unwrap(),
            llm: None,
            ram_blocks: 64,
            kv_ram_bytes: None,
            swap_path,
            audit: AuditLog::new(dir.join("audit.jsonl")),
            sim: None,
            sim_threads: None,
            #[cfg(feature = "gpu")]
            gpu: None,
        }
    }

    /// SmolLM2 loaded (os-image/fetch-model.sh puts it in dist/cache/models), or None.
    fn with_model(tag: &str) -> Option<RuntimeState> {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../dist/cache/models/SmolLM2-135M-Instruct-Q8_0.gguf");
        if !path.exists() {
            eprintln!("no {}: skipped", path.display());
            return None;
        }
        let mut s = state(tag);
        match s.handle(Request::LoadModel { path: path.to_string_lossy().into() }, &mut |_| {}) {
            Response::ModelLoaded { .. } => Some(s),
            other => panic!("{other:?}"),
        }
    }

    fn chat(s: &mut RuntimeState, prompt: &str, max_tokens: u32) -> Response {
        let req = Request::Chat {
            session_id: None,
            prompt: prompt.into(),
            system: None,
            max_tokens,
            temperature: 0.0,
            top_p: 1.0,
            seed: 0,
            raw: false,
            top_k: 0,
            min_p: 0.0,
            repeat_penalty: 1.0,
            stop: vec![],
            json_schema: None,
        };
        s.handle(req, &mut |_| {})
    }

    #[test]
    fn unknown_device_is_refused() {
        let mut s = state("unknown");
        match s.handle(Request::Device { name: Some("pi9".into()) }, &mut |_| {}) {
            Response::Error { message } => assert!(message.contains("no device pi9") && message.contains("pi5"), "{message}"),
            other => panic!("{other:?}"),
        }
        assert!(s.sim.is_none());
        assert!(sim_device("pi9", None).is_err());
    }

    #[test]
    fn device_request_sets_reports_and_clears() {
        let mut s = state("device");
        match s.handle(Request::Device { name: None }, &mut |_| {}) {
            Response::Device { current, presets } => {
                assert!(current.is_none());
                let pi5 = presets.iter().find(|d| d.name == "pi5").unwrap();
                assert!(!pi5.calibrated && pi5.threads == 4);
                assert!(presets.iter().find(|d| d.name == "m3").unwrap().calibrated);
            }
            other => panic!("{other:?}"),
        }
        match s.handle(Request::Device { name: Some("orin-nano".into()) }, &mut |_| {}) {
            Response::Device { current: Some(d), .. } => assert_eq!((d.name.as_str(), d.threads, d.calibrated), ("orin-nano", 6, false)),
            other => panic!("{other:?}"),
        }
        match s.handle(Request::Stats, &mut |_| {}) {
            Response::Stats(st) => assert_eq!(st.device, "orin-nano"),
            other => panic!("{other:?}"),
        }
        assert!(matches!(s.handle(Request::Device { name: Some("none".into()) }, &mut |_| {}), Response::Device { current: None, .. }));
        assert!(s.sim.is_none());
        // AIRT_DEVICE_THREADS: at most the device's hardware threads.
        assert_eq!(sim_device("i7-7567u", Some(9)).unwrap().unwrap().threads, 4);
        assert_eq!(sim_device("pi5", Some(2)).unwrap().unwrap().threads, 2);
    }

    #[test]
    fn sim_is_absent_without_a_device() {
        let Some(mut s) = with_model("nosim") else { return };
        match chat(&mut s, "What is the capital of France?", 3) {
            Response::ChatDone { sim, generated_tokens, .. } => assert!(sim.is_none() && generated_tokens > 0),
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn sim_counts_the_passes_that_ran() {
        let Some(mut s) = with_model("sim") else { return };
        assert!(matches!(s.handle(Request::Device { name: Some("pi5".into()) }, &mut |_| {}), Response::Device { current: Some(_), .. }));
        let (prompt, generated, stop, sim) = match chat(&mut s, "What is the capital of France?", 4) {
            Response::ChatDone { prompt_tokens, generated_tokens, stop, sim, .. } => (prompt_tokens, generated_tokens, stop, sim.expect("sim with a device")),
            other => panic!("{other:?}"),
        };
        assert_eq!((sim.device.as_str(), sim.threads, sim.calibrated), ("pi5", 4, false));
        assert!(sim.prefill_ms > 0.0 && sim.generate_ms > 0.0);
        assert_eq!(stop, "max_tokens");
        // The same passes predicted directly: the prompt up to each block's end, the
        // last batch with scores; then each generated token, the last one without.
        let llm = s.llm.as_ref().unwrap();
        let mut dev = device::preset("pi5").unwrap();
        dev.kv_row_pad = s.kv.row_shape().1;
        let mut prefill = 0.0;
        let mut pos = 0;
        while pos < prompt {
            let n = (TOKENS_PER_BLOCK - pos % TOKENS_PER_BLOCK).min(prompt - pos);
            let want = if pos + n == prompt { Logits::Last } else { Logits::None };
            prefill += device::pass_seconds(&llm.model, &dev, 4, pos, n, want);
            pos += n;
        }
        let generate: f64 = (0..generated)
            .map(|i| device::pass_seconds(&llm.model, &dev, 4, prompt + i, 1, if i + 1 < generated { Logits::Last } else { Logits::None }))
            .sum();
        assert!((sim.prefill_ms - prefill * 1e3).abs() < 1e-9 * prefill * 1e3, "{} vs {}", sim.prefill_ms, prefill * 1e3);
        assert!((sim.generate_ms - generate * 1e3).abs() < 1e-9 * generate * 1e3, "{} vs {}", sim.generate_ms, generate * 1e3);
    }
}
