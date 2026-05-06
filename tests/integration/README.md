# Integration Tests

Cross-crate integration tests for Cerememory.

Tests in this directory exercise the full stack: encoding, raw journal
preservation, decay, recall, association, lifecycle operations, transport
behavior, archive behavior, and optional LLM adapter paths.

Use the low-load helper during local development:

```bash
scripts/test-rust-cool.sh -p cerememory-integration-tests --test phase3
```

Run the full integration package when a change crosses store, engine, transport,
archive, or configuration boundaries:

```bash
scripts/test-rust-cool.sh -p cerememory-integration-tests
```

`llm_e2e` is ignored by default and reserved for explicit provider-secret
checks. The standard no-external-API path must pass without OpenAI, Anthropic,
or Gemini credentials.
