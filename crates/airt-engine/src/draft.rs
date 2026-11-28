//! Drafting from the context itself (prompt lookup, ported from PWL's
//! `lookup_draft.ts`): when the last few tokens already occurred earlier in
//! the prompt or the reply, the tokens that followed them there are a guess at
//! what comes next. The engine checks the guess in one batched pass
//! (`Engine::forward_batch` with `Logits::All`) and keeps the tokens the model
//! agrees with, so the reply is the model's own either way. No draft model: the
//! guess costs a scan of the context.
//!
//! It pays where a reply copies its input (rewrites, edits of code or text,
//! quotes) and finds nothing to draft in free prose.

/// The guess after `ctx`: of the earlier places where its last tokens occur,
/// the one matching the most of them (at least `min_n`, counted up to `max_n`;
/// the latest of equals), and up to `max_draft` tokens that followed it, with
/// how many tokens matched. Empty when no earlier place matches `min_n`.
/// Looks back over at most `window` tokens.
pub fn lookup_match(ctx: &[u32], max_draft: usize, min_n: usize, max_n: usize, window: usize) -> (Vec<u32>, usize) {
    let len = ctx.len();
    if max_draft < 1 || len < min_n + 1 {
        return (Vec::new(), 0);
    }
    let last = ctx[len - 1];
    let (mut best, mut best_end) = (0, 0);
    let lowest = len.saturating_sub(1 + window);
    let mut s = len - 1;
    while s > lowest {
        s -= 1;
        if ctx[s] != last {
            continue;
        }
        let mut m = 1;
        while m < max_n && s >= m && ctx[s - m] == ctx[len - 1 - m] {
            m += 1;
        }
        if m > best {
            best = m;
            best_end = s;
            if m == max_n {
                break;
            }
        }
    }
    if best < min_n {
        return (Vec::new(), 0);
    }
    (ctx[best_end + 1..len].iter().take(max_draft).copied().collect(), best)
}

/// `lookup_match` with PWL's defaults: 3 to 8 matching tokens, 16,384 back.
pub fn lookup_draft(ctx: &[u32], max_draft: usize) -> Vec<u32> {
    lookup_match(ctx, max_draft, 3, 8, 16_384).0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn drafts_what_followed_the_longest_earlier_match() {
        // ... 1 2 3 4 [5 6 7] ... 9 2 3 4 | draft 5 6 7
        let ctx = [1, 2, 3, 4, 5, 6, 7, 8, 9, 2, 3, 4];
        assert_eq!(lookup_match(&ctx, 3, 3, 8, 100), (vec![5, 6, 7], 3));
        assert_eq!(lookup_draft(&ctx, 2), vec![5, 6]);
        // The longer match wins over a later, shorter one.
        let ctx = [7, 1, 2, 3, 40, 9, 2, 3, 50, 1, 2, 3];
        assert_eq!(lookup_match(&ctx, 1, 2, 8, 100), (vec![40], 3));
    }

    #[test]
    fn nothing_without_a_long_enough_match() {
        assert!(lookup_draft(&[1, 2, 3, 4, 5], 4).is_empty());
        assert!(lookup_draft(&[1, 2, 9, 1, 2], 4).is_empty()); // two tokens match, three needed
        assert!(lookup_draft(&[], 4).is_empty());
        assert!(lookup_match(&[1, 2, 3, 1, 2, 3], 0, 3, 8, 100).0.is_empty());
    }
}
