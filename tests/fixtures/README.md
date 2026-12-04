# Test fixtures

- `reranker-vocab.txt`: the WordPiece vocabulary of the default reranker,
  `Xenova/ms-marco-MiniLM-L-4-v2` at revision `e8fdba61d478d042b338f7bcf7ba4e48ed7d46d7`
  (`vocab.txt`, Apache-2.0; SHA-256
  `07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3`). A lowercasing
  `BertWordPieceTokenizer` built from it gives the same token IDs as the model's
  `tokenizer.json`, so tests count the tokens the reranker sees without downloading the model.
- `decision-*`: receipts and outcome logs written by earlier howhard versions; each folder's
  `make_fixture.py` records how it was made.
- `codex-exec-*.jsonl`: a recorded `codex exec --json` stream for the usage adapter.
