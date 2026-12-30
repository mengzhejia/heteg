# WebKB and DDInter2 Migration Bundle

This archive contains two self-contained dataset folders. Arrays are NumPy `.npy` files and text files are UTF-8 JSON Lines (one JSON object per row).

## WebKB

- `node_text.jsonl`: 7,140 node records; each record contains `index`, `label`, and `text`.
- `edge_text.jsonl`: 14,002 undirected edge records with endpoint indices and edge text.
- `connections_edge_index.npy`: shape `(2, 28004)`, `int32`; bidirectional COO adjacency. Node indices refer to `node_text.jsonl` row/index.
- `labels.npy`: shape `(7140,)`, `int16`; aligned with node order. Class names/order are recorded in `embeddings/node_embedding_metadata.json`.
- `node_ids.npy`: original node IDs aligned to node rows.
- `embeddings/node_embeddings.npy`: shape `(7140, 768)`, `float16`, aligned with node rows.
- `embeddings/edge_embeddings.npy`: shape `(14002, 768)`, `float16`, aligned with undirected `edge_text.jsonl` order. For bidirectional message passing, reuse each edge vector for its reverse arc.
- Embedding metadata files record the encoder and ordering.

## DDInter2

This is the **ATC level-1 node-classification subgraph**, not the full unfiltered DDInter2 graph.

- `node_text.jsonl`: 1,676 nodes; each record includes drug ID, text, ATC codes/labels, and class label.
- `edge_text.jsonl`: 112,731 undirected edges with nonempty text, in graph edge-row order.
- `connections_edge_index.npy`: shape `(2, 225462)`, `int64`; both directions for every undirected edge. Node indices refer to `node_text.jsonl` row/index.
- `edge_source_row.npy`: 225,462 entries mapping each directed arc to its row in `edge_text.jsonl` and `embeddings/edge_embeddings.npy`.
- `labels.npy`: shape `(1676,)`, `int64`; class IDs aligned to node rows. The 14 ID-to-class names can be read from each node's `label`; see the included source notes for dataset context.
- `embeddings/node_embeddings.npy`: shape `(1676, 768)`, `float16`, aligned to node rows.
- `embeddings/edge_embeddings.npy`: shape `(112731, 768)`, `float16`, aligned to edge-text rows.
- Embedding metadata files record the encoder, maximum text length, and row order.

All embeddings use frozen DeBERTa-v3-base masked-mean representations. No model weights are included; experiments requiring re-encoding need the corresponding model separately.
