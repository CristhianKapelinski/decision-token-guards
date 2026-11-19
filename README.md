# decision-token-guards: reading the verdict of an LLM safety guard instead of generating it

Many open safety guards write their verdict as text, although the verdict is fixed by the first token they write after a known prefix. This artifact runs the same guard two ways, generating its official output or forcing that prefix and reading the verdict's probability from one pass over the input, and measures what changes: verdicts, accuracy against human labels, latency, throughput, energy and memory, with 16-, 8- and 4-bit weights. It applies the same measurement to open and hosted decision models, which answer a yes-or-no question with a probability and write no text.

## License

MIT, see [LICENSE](LICENSE).
