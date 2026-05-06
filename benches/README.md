# Benchmarks

Performance benchmarks for Cerememory core operations.

Compile all benchmarks without running them:

```bash
cargo bench --workspace --no-run --locked
```

Run benchmarks when you intentionally need performance measurements:

```bash
cargo bench --workspace
```

The release check compiles benchmarks to catch API drift without making every
release candidate wait for full benchmark execution.
