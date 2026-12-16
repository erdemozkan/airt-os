//! gpu-bench-shaderc IN.wgsl OUTDIR [NAME PRELUDE]: compiles one compute
//! shader (entry point `main`) to SPIR-V 1.3 with naga, PRELUDE (WGSL, such as
//! `const FAST = true;`) put before its text and NAME (default: the file's)
//! naming the output, and writes three variants:
//!
//! - `NAME.plain.spv`: as naga writes it.
//! - `NAME.spv`: every scalar float add, subtract, multiply and divide
//!   decorated `NoContraction` (naga never emits it), so a driver may not fuse
//!   a multiply and an add into one rounding.
//! - `NAME.fc.spv`: that, plus SPV_KHR_float_controls execution modes for
//!   32-bit floats: DenormPreserve, RoundingModeRTE, SignedZeroInfNanPreserve
//!   (the device must support VK_KHR_shader_float_controls and report them).
//! - `NAME.fconly.spv`: the execution modes without NoContraction.

use naga::back::spv;
use naga::valid::{Capabilities, ValidationFlags, Validator};

const OP_EXTENSION: u32 = 10;
const OP_EXT_INST_IMPORT: u32 = 11;
const OP_MEMORY_MODEL: u32 = 14;
const OP_ENTRY_POINT: u32 = 15;
const OP_EXECUTION_MODE: u32 = 16;
const OP_CAPABILITY: u32 = 17;
const OP_DECORATE: u32 = 71;
const DECORATION_NO_CONTRACTION: u32 = 42;
/// OpFAdd, OpFSub, OpFMul, OpFDiv, OpVectorTimesScalar.
const FLOAT_OPS: [u32; 5] = [129, 131, 133, 136, 142];

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() != 3 && args.len() != 5 {
        eprintln!("usage: gpu-bench-shaderc IN.wgsl OUTDIR [NAME PRELUDE]");
        std::process::exit(2);
    }
    let mut src = std::fs::read_to_string(&args[1]).expect("read the shader");
    let mut name = std::path::Path::new(&args[1]).file_stem().unwrap().to_string_lossy().into_owned();
    if args.len() == 5 {
        name = args[3].clone();
        src = format!("{}\n{src}", args[4]);
    }
    let module = naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| {
        eprintln!("{}", e.emit_to_string(&src));
        std::process::exit(1)
    });
    let info = Validator::new(ValidationFlags::all(), Capabilities::all()).validate(&module).unwrap_or_else(|e| {
        eprintln!("{name}: validation: {e:?}");
        std::process::exit(1)
    });
    let opts = spv::Options {
        lang_version: (1, 3),
        flags: spv::WriterFlags::empty(),
        bounds_check_policies: naga::proc::BoundsCheckPolicies::default(),
        zero_initialize_workgroup_memory: spv::ZeroInitializeWorkgroupMemoryMode::None,
        ..Default::default()
    };
    let pipe = spv::PipelineOptions { shader_stage: naga::ShaderStage::Compute, entry_point: "main".into() };
    let plain = spv::write_vec(&module, &info, &opts, Some(&pipe)).unwrap_or_else(|e| {
        eprintln!("{name}: spv: {e}");
        std::process::exit(1)
    });
    let (nc, count) = no_contraction(&plain);
    let fc = float_controls(&nc);
    let fconly = float_controls(&plain);
    let out = std::path::Path::new(&args[2]);
    for (suffix, words) in [("plain.spv", &plain), ("spv", &nc), ("fc.spv", &fc), ("fconly.spv", &fconly)] {
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        std::fs::write(out.join(format!("{name}.{suffix}")), bytes).expect("write");
    }
    println!("{name}: {} words, {count} float ops marked NoContraction", nc.len());
}

/// The instructions of a module after its 5-word header: (offset, opcode, word count).
fn instructions(w: &[u32]) -> Vec<(usize, u32, usize)> {
    let mut v = Vec::new();
    let mut i = 5;
    while i < w.len() {
        let n = (w[i] >> 16) as usize;
        assert!(n > 0, "bad SPIR-V");
        v.push((i, w[i] & 0xffff, n));
        i += n;
    }
    v
}

fn is_type_or_constant(op: u32) -> bool {
    (19..=39).contains(&op) || (41..=52).contains(&op)
}

/// `OpDecorate %r NoContraction` for the result of every scalar float
/// arithmetic instruction, put at the end of the annotations (just before
/// the first type declaration).
fn no_contraction(w: &[u32]) -> (Vec<u32>, usize) {
    let ins = instructions(w);
    // Results of the marked ops: word 2 (after the result type).
    let ids: Vec<u32> = ins.iter().filter(|(_, op, _)| FLOAT_OPS.contains(op)).map(|&(i, _, _)| w[i + 2]).collect();
    let at = ins.iter().find(|(_, op, _)| is_type_or_constant(*op)).expect("no types").0;
    let mut out = w[..at].to_vec();
    for id in &ids {
        out.extend_from_slice(&[(3 << 16) | OP_DECORATE, *id, DECORATION_NO_CONTRACTION]);
    }
    out.extend_from_slice(&w[at..]);
    (out, ids.len())
}

/// Add SPV_KHR_float_controls and its three 32-bit execution modes.
fn float_controls(w: &[u32]) -> Vec<u32> {
    let ins = instructions(w);
    let entry = ins.iter().find(|(_, op, _)| *op == OP_ENTRY_POINT).map(|&(i, _, _)| w[i + 2]).expect("no entry point");
    // Capabilities DenormPreserve 4464, SignedZeroInfNanPreserve 4466, RoundingModeRTE 4467.
    let caps = [4464u32, 4466, 4467];
    // Execution modes DenormPreserve 4459, SignedZeroInfNanPreserve 4461, RoundingModeRTE 4462.
    let modes = [4459u32, 4461, 4462];
    let ext = string_words("SPV_KHR_float_controls");
    let mut out = w[..5].to_vec();
    for &(i, op, n) in &ins {
        if op == OP_EXT_INST_IMPORT || op == OP_MEMORY_MODEL {
            // After the capabilities and extensions, before the imports: the extension (once).
            if !out.iter().any(|&x| x == ((1 + ext.len() as u32) << 16 | OP_EXTENSION) ) {
                out.push(((1 + ext.len() as u32) << 16) | OP_EXTENSION);
                out.extend_from_slice(&ext);
            }
        }
        out.extend_from_slice(&w[i..i + n]);
        if op == OP_CAPABILITY && w[i + 1] == 1 {
            for c in caps {
                out.extend_from_slice(&[(2 << 16) | OP_CAPABILITY, c]);
            }
        }
        if op == OP_EXECUTION_MODE {
            for m in modes {
                out.extend_from_slice(&[(4 << 16) | OP_EXECUTION_MODE, entry, m, 32]);
            }
        }
    }
    out
}

/// A SPIR-V literal string: UTF-8, NUL-terminated, padded to whole words.
fn string_words(s: &str) -> Vec<u32> {
    let mut b = s.as_bytes().to_vec();
    b.push(0);
    while b.len() % 4 != 0 {
        b.push(0);
    }
    b.chunks(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}
