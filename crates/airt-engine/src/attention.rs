//! Attention over the cache for the query heads of a batch of tokens.
//!
//! A job takes one key/value head and a run of the query heads that use it: the
//! batch's tokens in order, each token's heads of that group in order. The cache
//! is read in runs of positions (`KvStore::slots`, one call per run), cut into
//! chunks of `CHUNK` positions that stay in the L1 cache while every query of the
//! job goes over them: the keys first (scores), then, after the softmax, the
//! values. Each token attends to the positions up to its own.
//!
//! Each query's numbers are computed exactly as for that head alone: its product
//! with each key in `KvLayout::key_dot`'s order, the same softmax, and the
//! weighted values added in position order as `KvLayout::add_value` adds them.
//! So the result depends neither on the batch, nor on which queries share a job,
//! nor on the number of threads. On aarch64 the f32 cache has NEON loops (the
//! same operations, lane by lane): the scores in tiles of four keys by two
//! queries, the values four queries per value read; other formats and targets
//! call `key_dot` and `add_value`.

use crate::expf;
use crate::infer::KvStore;
use crate::kvcache::{KvFormat, KvLayout};
use crate::pool::{Padded, Pool, SyncPtr};
use std::sync::atomic::{AtomicUsize, Ordering};

/// Positions read at a time: 64 keys or values of a 128-wide head are 32 KiB.
const CHUNK: usize = 64;
/// Queries per job at most.
const MAX_Q: usize = 16;

/// One query head of one token.
#[derive(Clone, Copy)]
struct Query {
    /// Its `head_dim` values.
    q: *const f32,
    /// It attends to positions `0..len`.
    len: usize,
    /// Its scores, `len` of them; after the softmax, its weights.
    scores: *mut f32,
    /// Its output, `head_dim` values.
    out: *mut f32,
}

/// Each query's scores turned into weights, as for one head alone: the
/// exponentials (`expf`: correctly rounded, the same on every target) of the
/// scores less their maximum, each divided by their sum, added up in
/// position order. The exponentials come first, query by query
/// (nothing carried from one call to the next), then the sums, several queries
/// side by side so that their additions overlap, then the divisions.
///
/// # Safety
/// As `attend`.
unsafe fn softmax(qs: &[Query]) {
    let row = |q: &Query| unsafe { std::slice::from_raw_parts_mut(q.scores, q.len) };
    for q in qs {
        let sc = row(q);
        let max = sc.iter().fold(f32::NEG_INFINITY, |m, &s| m.max(s));
        expf::exp_sub(sc, max);
    }
    for g in qs.chunks(SUMS) {
        let mut sums = [0f32; SUMS];
        // A full group first adds up the positions all its queries have, side by side.
        let mut common = 0;
        if let Ok(g) = <&[Query; SUMS]>::try_from(g) {
            common = g.iter().map(|q| q.len).min().unwrap();
            for p in 0..common {
                for (sum, q) in sums.iter_mut().zip(g) {
                    *sum += unsafe { *q.scores.add(p) };
                }
            }
        }
        for (sum, q) in sums.iter_mut().zip(g) {
            let sc = row(q);
            for &s in &sc[common..] {
                *sum += s;
            }
            for s in sc {
                *s /= *sum;
            }
        }
    }
}

/// Queries whose sums `softmax` adds up side by side.
const SUMS: usize = 8;

/// Whether the f32 cache has the NEON loops.
const NEON: bool = cfg!(all(target_arch = "aarch64", target_endian = "little"));

const NO_QUERY: Query = Query { q: std::ptr::null(), len: 0, scores: std::ptr::null_mut(), out: std::ptr::null_mut() };

/// One sequence of a pass, for `attention`: its cache, whose positions up to
/// `pos + n` hold every one of its tokens' keys and values, its first position
/// and tokens, and the index of its first token among the pass's tokens.
#[derive(Clone, Copy)]
pub(crate) struct AttnSeq<'a> {
    pub kv: &'a dyn KvStore,
    pub pos: usize,
    pub n: usize,
    pub t0: usize,
}

/// The attention of each sequence's tokens `pos .. pos + n` over layer `l` of its
/// own cache. `q` holds each token of the pass's `n_head` query heads (rotated
/// where the cache format asks), the sequences' tokens one after another (a
/// sequence's at `t0 ..`); `out` gets each token's outputs in the same places.
/// A sequence's token t has the weights of its head h afterwards in
/// `scores[base + (t * n_head + h) * (pos + n)..][..pos + t + 1]`, `base` the sum
/// of `n * n_head * (pos + n)` over the sequences before it.
///
/// The jobs of all the sequences share the pool's threads in one run; each query
/// is computed as alone (see the module's notes), so a sequence's numbers do not
/// depend on the others in the pass.
#[allow(clippy::too_many_arguments)]
pub(crate) fn attention(pool: &Pool, seqs: &[AttnSeq], layout: &KvLayout, l: usize, q: &[f32], n_head: usize, scale: f32, scores: &mut Vec<f32>, out: &mut [f32]) {
    let (hd, n_kv) = (layout.head_dim, layout.n_kv_head);
    let group = n_head / n_kv;
    let qd = n_head * hd;
    let total: usize = seqs.iter().map(|s| s.n).sum();
    assert!(group * n_kv == n_head && q.len() == total * qd && out.len() == total * qd, "attention: shapes");
    assert!(seqs.iter().all(|s| s.t0 + s.n <= total), "attention: a sequence past the pass's tokens");
    scores.resize(seqs.iter().map(|s| s.n * n_head * (s.pos + s.n)).sum(), 0.0);
    // The queries of a key/value head, `n * group` per sequence, in jobs of `per` (fewer when
    // the sequence has fewer): each sequence's jobs after the previous one's.
    let per = queries_per_job(total * group, n_kv, pool.threads());
    let jobs_of = |s: &AttnSeq| n_kv * (s.n * group).div_ceil(per.min(s.n * group).max(1));
    let all_jobs: usize = seqs.iter().map(jobs_of).sum();
    let (sc, o) = (SyncPtr(scores.as_mut_ptr()), SyncPtr(out.as_mut_ptr()));
    let next = Padded(AtomicUsize::new(0));
    pool.run(&|_| loop {
        let mut job = next.fetch_add(1, Ordering::Relaxed);
        if job >= all_jobs {
            break;
        }
        // The job's sequence, and where its scores start.
        let mut base = 0;
        let mut s = &seqs[0];
        for seq in seqs {
            s = seq;
            let j = jobs_of(seq);
            if job < j {
                break;
            }
            job -= j;
            base += seq.n * n_head * (seq.pos + seq.n);
        }
        let (pos, n_ctx, per) = (s.pos, s.pos + s.n, per.min(s.n * group).max(1));
        let (kvh, first) = (job % n_kv, job / n_kv * per);
        let mut qs = [NO_QUERY; MAX_Q];
        let count = per.min(s.n * group - first);
        for (i, query) in qs[..count].iter_mut().enumerate() {
            let (t, h) = ((first + i) / group, kvh * group + (first + i) % group);
            let tq = (s.t0 + t) * qd + h * hd;
            // SAFETY: within `scores` (this sequence's n * n_head rows of n_ctx after `base`) and `out`.
            *query = unsafe { Query { q: q[tq..].as_ptr(), len: pos + t + 1, scores: sc.get().add(base + (t * n_head + h) * n_ctx), out: o.get().add(tq) } };
        }
        // SAFETY: every query's scores row and output are its own (each
        // (sequence, token, head) is in one job), and `q` is not written meanwhile.
        unsafe { attend(s.kv, layout, l, kvh, scale, &qs[..count]) };
    });
}

/// Queries per job: up to `MAX_Q`, so that a chunk of keys and values is read
/// from memory once for many queries, but fewer while that leaves under two
/// jobs per thread.
fn queries_per_job(queries: usize, n_kv: usize, threads: usize) -> usize {
    let mut per = MAX_Q.min(queries).max(1);
    while per > 1 && n_kv * queries.div_ceil(per) < 2 * threads {
        per = per.div_ceil(2);
    }
    per
}

/// Call `f(first position, first slot, stride, count)` for each chunk of
/// positions `0..end` of layer `l`, at most `CHUNK` slots that lie `stride`
/// bytes apart.
fn each_chunk(kv: &dyn KvStore, l: usize, end: usize, slot_bytes: usize, mut f: impl FnMut(usize, *const u8, usize, usize)) {
    let mut p = 0;
    while p < end {
        let run = kv.slots(l, p, end - p);
        let count = run.count.min(end - p);
        assert!(count >= 1 && run.bytes.len() >= (count - 1) * run.stride + slot_bytes, "KvStore::slots: a run shorter than its count");
        for c in (0..count).step_by(CHUNK) {
            // SAFETY: inside `run.bytes` (checked above).
            f(p + c, unsafe { run.bytes.as_ptr().add(c * run.stride) }, run.stride, (count - c).min(CHUNK));
        }
        p += count;
    }
}

/// The attention of `qs`, which all use key/value head `kvh`, over layer `l`.
///
/// # Safety
/// Each query's pointers are valid for its `head_dim` values, `len` scores
/// and `head_dim` outputs, no two queries share scores or outputs, and its
/// positions `0..len` are in `kv`.
unsafe fn attend(kv: &dyn KvStore, layout: &KvLayout, l: usize, kvh: usize, scale: f32, qs: &[Query]) {
    let hd = layout.head_dim;
    let sb = layout.slot_bytes();
    let kb = layout.key_head_bytes();
    let (koff, voff) = (kvh * kb, layout.n_kv_head * kb + kvh * layout.value_head_bytes());
    let end = qs.iter().map(|q| q.len).max().unwrap_or(0);
    let neon = NEON && layout.format == KvFormat::F32;
    let slot = |base: *const u8, stride: usize, s: usize| unsafe { std::slice::from_raw_parts(base.add(s * stride), sb) };
    let query = |q: &Query| unsafe { std::slice::from_raw_parts(q.q, hd) };

    // Scores.
    each_chunk(kv, l, end, sb, |p0, base, stride, count| {
        if neon {
            unsafe { neon::key_tiles(qs, base.add(koff), stride, count, hd, p0, scale) };
            return;
        }
        for q in qs {
            let qv = query(q);
            for s in 0..count.min(q.len.saturating_sub(p0)) {
                unsafe { *q.scores.add(p0 + s) = layout.key_dot(slot(base, stride, s), kvh, qv) * scale };
            }
        }
    });

    // Softmax, as for one head alone.
    unsafe { softmax(qs) };
    for q in qs {
        unsafe { std::slice::from_raw_parts_mut(q.out, hd) }.fill(0.0);
    }

    // The weighted values, in position order for each query.
    each_chunk(kv, l, end, sb, |p0, base, stride, count| {
        let mut rest = qs;
        while !rest.is_empty() {
            let take = if neon { [4, 2, 1].into_iter().find(|&k| k <= rest.len()).unwrap() } else { rest.len() };
            let (g, r) = rest.split_at(take);
            rest = r;
            // Positions every query of the group attends to, then each one's own.
            let mut all = 0;
            if neon {
                all = count.min(g.iter().map(|q| q.len).min().unwrap().saturating_sub(p0));
                let values = unsafe { base.add(voff) };
                unsafe {
                    match take {
                        4 => neon::add_values::<4>(g, values, stride, all, hd, p0),
                        2 => neon::add_values::<2>(g, values, stride, all, hd, p0),
                        _ => neon::add_values::<1>(g, values, stride, all, hd, p0),
                    }
                }
            }
            for q in g {
                let out = unsafe { std::slice::from_raw_parts_mut(q.out, hd) };
                for s in all..count.min(q.len.saturating_sub(p0)) {
                    layout.add_value(slot(base, stride, s), kvh, unsafe { *q.scores.add(p0 + s) }, out);
                }
            }
        }
    });
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
mod neon {
    //! The f32 cache's loops, with the operations of `key_dot` and `add_value`
    //! (a multiply, then an add, never fused) lane by lane.
    use super::Query;
    use std::arch::aarch64::*;

    /// Each of the N queries' products with `count` keys (`stride` bytes
    /// apart, from position `p0`) times `scale`, into its scores where the
    /// position is below its length. As `key_dot`: eight sums, lane j adding
    /// up dimensions j, j + 8, ...; then `(s0 + s4) + (s1 + s5) + ((s2 + s6) + (s3 + s7))`.
    ///
    /// # Safety
    /// The keys are `head_dim` (a multiple of 8) f32s each; as `attend`.
    pub(super) unsafe fn key_dots<const N: usize>(qs: &[Query], keys: *const u8, stride: usize, count: usize, hd: usize, p0: usize, scale: f32) {
        let q: [*const f32; N] = std::array::from_fn(|i| qs[i].q);
        for s in 0..count {
            let k = keys.add(s * stride) as *const f32;
            let mut lo = [vdupq_n_f32(0.0); N];
            let mut hi = [vdupq_n_f32(0.0); N];
            for c in (0..hd).step_by(8) {
                let (k0, k1) = (vld1q_f32(k.add(c)), vld1q_f32(k.add(c + 4)));
                for i in 0..N {
                    lo[i] = vaddq_f32(lo[i], vmulq_f32(vld1q_f32(q[i].add(c)), k0));
                    hi[i] = vaddq_f32(hi[i], vmulq_f32(vld1q_f32(q[i].add(c + 4)), k1));
                }
            }
            let p = p0 + s;
            for i in 0..N {
                if p < qs[i].len {
                    let t = vaddq_f32(lo[i], hi[i]);
                    let dot = (vgetq_lane_f32::<0>(t) + vgetq_lane_f32::<1>(t)) + (vgetq_lane_f32::<2>(t) + vgetq_lane_f32::<3>(t));
                    *qs[i].scores.add(p) = dot * scale;
                }
            }
        }
    }

    /// Every query's scores at positions `p0 .. p0 + count`, as `key_dots`, but
    /// four keys at a time against two queries at a time, keys outermost.
    ///
    /// # Safety
    /// As `key_dots`.
    pub(super) unsafe fn key_tiles(qs: &[Query], keys: *const u8, stride: usize, count: usize, hd: usize, p0: usize, scale: f32) {
        let mut s = 0;
        while s + 4 <= count {
            let p = p0 + s;
            let k = keys.add(s * stride);
            let mut rest = qs;
            while !rest.is_empty() {
                let take = rest.len().min(2);
                let (g, r) = rest.split_at(take);
                rest = r;
                if g.iter().any(|q| q.len > p) {
                    if take == 2 {
                        tile::<2>(g, k, stride, hd, p, scale);
                    } else {
                        tile::<1>(g, k, stride, hd, p, scale);
                    }
                }
            }
            s += 4;
        }
        if s < count {
            let k = keys.add(s * stride);
            let mut rest = qs;
            while !rest.is_empty() {
                let take = [8, 4, 2, 1].into_iter().find(|&n| n <= rest.len()).unwrap();
                let (g, r) = rest.split_at(take);
                rest = r;
                let to = (count - s).min(g.iter().map(|q| q.len).max().unwrap().saturating_sub(p0 + s));
                match take {
                    8 => key_dots::<8>(g, k, stride, to, hd, p0 + s, scale),
                    4 => key_dots::<4>(g, k, stride, to, hd, p0 + s, scale),
                    2 => key_dots::<2>(g, k, stride, to, hd, p0 + s, scale),
                    _ => key_dots::<1>(g, k, stride, to, hd, p0 + s, scale),
                }
            }
        }
    }

    /// Q queries against the four keys at `k` (`stride` bytes apart), for position `p` on.
    #[inline(always)]
    unsafe fn tile<const Q: usize>(qs: &[Query], k: *const u8, stride: usize, hd: usize, p: usize, scale: f32) {
        let q: [*const f32; Q] = std::array::from_fn(|i| qs[i].q);
        let k: [*const f32; 4] = std::array::from_fn(|j| k.add(j * stride) as *const f32);
        let mut lo = [[vdupq_n_f32(0.0); 4]; Q];
        let mut hi = [[vdupq_n_f32(0.0); 4]; Q];
        for c in (0..hd).step_by(8) {
            let kl: [float32x4_t; 4] = std::array::from_fn(|j| vld1q_f32(k[j].add(c)));
            for i in 0..Q {
                let ql = vld1q_f32(q[i].add(c));
                for j in 0..4 {
                    lo[i][j] = vaddq_f32(lo[i][j], vmulq_f32(ql, kl[j]));
                }
            }
            let kh: [float32x4_t; 4] = std::array::from_fn(|j| vld1q_f32(k[j].add(c + 4)));
            for i in 0..Q {
                let qh = vld1q_f32(q[i].add(c + 4));
                for j in 0..4 {
                    hi[i][j] = vaddq_f32(hi[i][j], vmulq_f32(qh, kh[j]));
                }
            }
        }
        for i in 0..Q {
            let t: [float32x4_t; 4] = std::array::from_fn(|j| vaddq_f32(lo[i][j], hi[i][j]));
            // Lane j: (t_j0 + t_j1) + (t_j2 + t_j3), as key_dots' sum.
            let d = vmulq_n_f32(vpaddq_f32(vpaddq_f32(t[0], t[1]), vpaddq_f32(t[2], t[3])), scale);
            let (len, out) = (qs[i].len, qs[i].scores.add(p));
            if p + 4 <= len {
                vst1q_f32(out, d);
            } else {
                let d: [f32; 4] = std::mem::transmute(d);
                for (j, v) in d.into_iter().enumerate() {
                    if p + j < len {
                        *out.add(j) = v;
                    }
                }
            }
        }
    }

    /// `out += weight * value` for each of the N queries and each of `count`
    /// values (`stride` bytes apart, from position `p0`, all below every
    /// query's length), in position order, as `add_value`.
    ///
    /// # Safety
    /// As `key_dots`.
    pub(super) unsafe fn add_values<const N: usize>(qs: &[Query], values: *const u8, stride: usize, count: usize, hd: usize, p0: usize) {
        if count == 0 {
            return;
        }
        let mut d = 0;
        while d + 16 <= hd {
            dims::<N, 4>(qs, values, stride, count, p0, d);
            d += 16;
        }
        if d < hd {
            dims::<N, 2>(qs, values, stride, count, p0, d);
        }
    }

    /// `add_values` for dimensions `d .. d + 4 * R`, kept in registers over every position.
    #[inline(always)]
    unsafe fn dims<const N: usize, const R: usize>(qs: &[Query], values: *const u8, stride: usize, count: usize, p0: usize, d: usize) {
        let mut acc = [[vdupq_n_f32(0.0); R]; N];
        for i in 0..N {
            for (r, a) in acc[i].iter_mut().enumerate() {
                *a = vld1q_f32(qs[i].out.add(d + 4 * r));
            }
        }
        let w: [*const f32; N] = std::array::from_fn(|i| qs[i].scores.add(p0) as *const f32);
        for s in 0..count {
            let v = (values.add(s * stride) as *const f32).add(d);
            let vs: [float32x4_t; R] = std::array::from_fn(|r| vld1q_f32(v.add(4 * r)));
            for i in 0..N {
                let wi = *w[i].add(s);
                for r in 0..R {
                    acc[i][r] = vaddq_f32(acc[i][r], vmulq_n_f32(vs[r], wi));
                }
            }
        }
        for i in 0..N {
            for (r, a) in acc[i].iter().enumerate() {
                vst1q_f32(qs[i].out.add(d + 4 * r), *a);
            }
        }
    }
}

/// Never called: `NEON` is false here.
#[cfg(not(all(target_arch = "aarch64", target_endian = "little")))]
mod neon {
    use super::Query;

    pub(super) unsafe fn add_values<const N: usize>(_: &[Query], _: *const u8, _: usize, _: usize, _: usize, _: usize) {
        unreachable!()
    }

    pub(super) unsafe fn key_tiles(_: &[Query], _: *const u8, _: usize, _: usize, _: usize, _: usize, _: f32) {
        unreachable!()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::infer::Slots;

    /// The attention before batching (P11 phase 2), kept as the reference:
    /// query heads `qs` of one token over positions `0..len`, a slot at a time.
    #[allow(clippy::too_many_arguments)]
    fn attend_reference(kv: &dyn KvStore, layout: &KvLayout, l: usize, kvh: usize, qs: &[f32], scale: f32, len: usize, stride: usize, scores: &mut [f32], out: &mut [f32]) {
        let hd = layout.head_dim;
        for p in 0..len {
            let slot = kv.slot(l, p);
            for (h, q) in qs.chunks_exact(hd).enumerate() {
                scores[h * stride + p] = layout.key_dot(slot, kvh, q) * scale;
            }
        }
        for h in 0..qs.len() / hd {
            let sc = &mut scores[h * stride..h * stride + len];
            let max = sc.iter().fold(f32::NEG_INFINITY, |m, &s| m.max(s));
            let mut sum = 0.0;
            for s in sc.iter_mut() {
                *s = expf::exp_f32(*s - max);
                sum += *s;
            }
            for s in sc.iter_mut() {
                *s /= sum;
            }
        }
        out.fill(0.0);
        for p in 0..len {
            let slot = kv.slot(l, p);
            for (h, o) in out.chunks_exact_mut(hd).enumerate() {
                layout.add_value(slot, kvh, scores[h * stride + p], o);
            }
        }
    }

    /// Two layers of slots, `pad` bytes between them, handed out in runs of
    /// at most `run` (0: a slot at a time, through the default `slots`).
    struct TestKv {
        slot_bytes: usize,
        stride: usize,
        run: usize,
        layers: Vec<Vec<u8>>,
    }

    impl KvStore for TestKv {
        fn slot(&self, layer: usize, pos: usize) -> &[u8] {
            &self.layers[layer][pos * self.stride..pos * self.stride + self.slot_bytes]
        }
        fn slot_mut(&mut self, layer: usize, pos: usize) -> &mut [u8] {
            &mut self.layers[layer][pos * self.stride..pos * self.stride + self.slot_bytes]
        }
        fn slots(&self, layer: usize, pos: usize, max: usize) -> Slots<'_> {
            if self.run == 0 {
                let s = self.slot(layer, pos);
                return Slots { bytes: s, stride: s.len(), count: 1 };
            }
            // Runs end at multiples of `run`, as airtd's blocks do.
            let count = (self.run - pos % self.run).min(max);
            let start = pos * self.stride;
            Slots { bytes: &self.layers[layer][start..start + (count - 1) * self.stride + self.slot_bytes], stride: self.stride, count }
        }
    }

    fn values(n: usize, seed: u32) -> Vec<f32> {
        let mut s = seed | 1;
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                (s % 4001) as f32 / 1000.0 - 2.0
            })
            .collect()
    }

    #[test]
    fn the_batched_attention_matches_one_head_at_a_time_to_the_bit() {
        let pools: Vec<Pool> = [1, 3].into_iter().map(Pool::new).collect();
        // (format, head_dim, key/value heads, query heads per key/value head)
        let shapes = [
            (KvFormat::F32, 64, 2, 1),
            (KvFormat::F32, 40, 1, 3),
            (KvFormat::F32, 128, 2, 2),
            (KvFormat::F32, 64, 1, 8),
            (KvFormat::Int8, 64, 2, 2),
            (KvFormat::Int8All, 64, 1, 3),
        ];
        let mut checked = 0;
        for (si, &(format, hd, n_kv, group)) in shapes.iter().enumerate() {
            let layout = KvLayout::new(format, n_kv, hd);
            assert_eq!(layout.format, format);
            let n_head = n_kv * group;
            let qd = n_head * hd;
            let max_pos = 90;
            let sb = layout.slot_bytes();
            for (run, pad) in [(0, 0), (16, 0), (5, 12), (1000, 4)] {
                let stride = sb + pad;
                let mut kv = TestKv { slot_bytes: sb, stride, run, layers: vec![vec![0u8; max_pos * stride]; 2] };
                for l in 0..2 {
                    for p in 0..max_pos {
                        let kvv = values(2 * n_kv * hd, (si * 1000 + l * 100 + p) as u32 + 7);
                        layout.write(kv.slot_mut(l, p), &kvv[..n_kv * hd], &kvv[n_kv * hd..]);
                    }
                }
                let scale = 1.0 / (hd as f32).sqrt();
                // Cache lengths 1..=90 over the cases (pos + n), every batch size 1..=17.
                for pos in [0, 1, 2, 7, 15, 16, 17, 31, 46, 63, 64, 65, 72] {
                    for n in 1..=17 {
                        if (n + pos) % 3 != (si + run) % 3 && n != 1 && n != 17 {
                            continue;
                        }
                        let l = (pos + n) % 2;
                        let q = values(n * qd, (pos * 31 + n) as u32);
                        let n_ctx = pos + n;
                        let mut want_scores = vec![0f32; n * n_head * n_ctx];
                        let mut want = vec![0f32; n * qd];
                        for t in 0..n {
                            for kvh in 0..n_kv {
                                let h0 = kvh * group;
                                let rows = &mut want_scores[(t * n_head + h0) * n_ctx..];
                                attend_reference(&kv, &layout, l, kvh, &q[t * qd + h0 * hd..t * qd + (h0 + group) * hd], scale, pos + t + 1, n_ctx, rows, &mut want[t * qd + h0 * hd..t * qd + (h0 + group) * hd]);
                            }
                        }
                        for pool in &pools {
                            let mut scores = Vec::new();
                            let mut got = vec![f32::NAN; n * qd];
                            attention(pool, &[AttnSeq { kv: &kv, pos, n, t0: 0 }], &layout, l, &q, n_head, scale, &mut scores, &mut got);
                            let differ = got.iter().zip(&want).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
                            assert!(differ == 0, "{format} hd {hd} kv {n_kv} group {group} run {run} pos {pos} n {n} threads {}: {differ} outputs differ", pool.threads());
                            for t in 0..n {
                                for h in 0..n_head {
                                    let r = (t * n_head + h) * n_ctx;
                                    let len = pos + t + 1;
                                    assert!(scores[r..r + len].iter().zip(&want_scores[r..r + len]).all(|(a, b)| a.to_bits() == b.to_bits()), "{format} weights of token {t} head {h}");
                                }
                            }
                            checked += 1;
                        }
                    }
                }
            }
        }
        assert!(checked > 1000, "{checked} cases");
    }

    #[test]
    fn jobs_leave_no_thread_idle_when_they_can() {
        assert_eq!(queries_per_job(32, 8, 4), 16);
        assert_eq!(queries_per_job(2, 8, 4), 2);
        assert_eq!(queries_per_job(1, 1, 8), 1);
        assert_eq!(queries_per_job(64, 1, 4), 8);
        assert!((1..200).all(|q| (1..=MAX_Q).contains(&queries_per_job(q, 3, 5))));
    }
}
