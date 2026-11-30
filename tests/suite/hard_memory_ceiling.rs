//! hard-memory-ceiling, the item's test code: the bytes the allocator holds.

use std::alloc::{Layout, alloc, alloc_zeroed, dealloc, realloc};
use std::hint::black_box;
use std::process::Command;

const CHILD: &str = "GROBX_HELD_CHILD";

/// The bytes another thread of the child may ask for between two readings.
const NOISE: u64 = 64 << 10;

/// In a child process of the suite's binary, which runs this test alone:
/// `held` grows by a block's size where the allocator serves it, zeroed or
/// not, moves by the difference where a block grows or shrinks, and falls
/// back where the block is freed. The parent runs the child.
#[test]
fn held_counts_the_blocks() {
    if std::env::var_os(CHILD).is_some() {
        const MIB: usize = 1 << 20;
        let mut failed = Vec::new();
        let mut moved = |case: &str, before: u64, want: i128| {
            let got = i128::from(grobx::held()) - i128::from(before);
            if (got - want).unsigned_abs() > u128::from(NOISE) {
                failed.push(format!("{case}: held moved by {got}, not {want}"));
            }
        };
        let layout = Layout::from_size_align(MIB, 8).unwrap();
        let start = grobx::held();
        // SAFETY: the layout is of nonzero size; every block is freed below
        // at the layout it holds then. black_box keeps the compiler from
        // dropping a request whose block nothing reads.
        unsafe {
            let p = black_box(alloc(layout));
            assert!(!p.is_null(), "a block of 1 MiB");
            moved("alloc", start, 1 << 20);
            let q = black_box(alloc_zeroed(layout));
            assert!(!q.is_null(), "a zeroed block of 1 MiB");
            moved("alloc_zeroed", start, 2 << 20);
            let p = black_box(realloc(p, layout, 4 * MIB));
            assert!(!p.is_null(), "a block grown to 4 MiB");
            moved("realloc grown", start, 5 << 20);
            let p = black_box(realloc(
                p,
                Layout::from_size_align(4 * MIB, 8).unwrap(),
                MIB / 2,
            ));
            assert!(!p.is_null(), "a block shrunk to 512 KiB");
            moved("realloc shrunk", start, (3 << 20) / 2);
            dealloc(p, Layout::from_size_align(MIB / 2, 8).unwrap());
            dealloc(q, layout);
        }
        moved("dealloc", start, 0);
        assert!(failed.is_empty(), "{failed:#?}");
        return;
    }
    let exe = std::env::current_exe().expect("the test binary knows its path");
    let out = Command::new(&exe)
        .args([
            "hard_memory_ceiling::held_counts_the_blocks",
            "--exact",
            "--nocapture",
            "--test-threads=1",
        ])
        .env(CHILD, "1")
        .output()
        .unwrap_or_else(|e| panic!("{exe}: {e}", exe = exe.display()));
    let said = String::from_utf8_lossy(&out.stdout);
    assert!(out.status.success(), "the child failed: {out:?}");
    assert!(said.contains("1 passed"), "the child ran no test: {said}");
}
