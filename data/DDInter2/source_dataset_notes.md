# DDInter2 ATC level-1 node classification

This induced graph excludes 263 drugs without an ATC code and their 17,690 incident undirected edges. It contains 1,676 drug nodes, 112,731 unique undirected edges with nonempty text, and 14 ATC level-1 classes. The 293 drugs with multiple level-1 classes receive the class from their lexicographically smallest full ATC code; the complete ATC label list remains in `node.jsonl`. The original unfiltered graph is retained in `data/ddinter2/graph/` as source data.

`edge.jsonl` has one entry per undirected pair. `edge_index.npy` contains both directions (225,462 arcs), and `gnn_input/AskUbuntu/edge_source_row.npy` maps both arcs to the same undirected text/feature row. The `AskUbuntu` directory is only a CLI alias for the existing trainer; it does not contain AskUbuntu data.

Node and edge texts are encoded using the repository's original frozen DeBERTa-v3-base masked-mean encoder with a 512-token maximum. The original six-model trainer uses an unstratified 50/25/25 split with seed 42 (838/419/419), 3 layers, hidden size 256, 4 heads, dropout 0.5, at most 500 epochs, and validation-accuracy checkpoint selection with patience 50. No model or training code was changed. Its no-edge-text mode supplies no edge attributes except for GINEConv and TransformerConv, which receive zero edge vectors as required by the original trainer.

```bash
python experiments/ddinter2/prepare_training_input.py package
python experiments/ddinter2/prepare_training_input.py adapt --seed 42
python experiments/gatv2/encode_uploaded_text.py AskUbuntu node --archive data/ddinter2/atc/level1/encoding_source.zip --output data/ddinter2/atc/level1/encoded --model models/deberta-v3-base --max-length 512
python experiments/gatv2/encode_uploaded_text.py AskUbuntu edge --archive data/ddinter2/atc/level1/encoding_source.zip --output data/ddinter2/atc/level1/encoded --model models/deberta-v3-base --max-length 512
python experiments/gatv2/compare_uploaded_graphs.py AskUbuntu GATConv --data data/ddinter2/atc/level1/gnn_input --output results/ddinter2_atc_level1_seed42 --seed 42
python experiments/gatv2/compare_uploaded_graphs.py AskUbuntu GATConv --no-edge-text --data data/ddinter2/atc/level1/gnn_input --output results/ddinter2_atc_level1_seed42 --seed 42
```

Replace `GATConv` with `GATv2Conv`, `GeneralConv`, `GINEConv`, `TransformerConv`, or `GENConv` to reproduce the other experiments. The saved JSON results and best checkpoints are under `results/ddinter2_atc_level1_seed42/AskUbuntu/`.

## Second seed and matched GAT configurations

The seed-43 split is in `gnn_input_seed43/` and uses the same source graph and embeddings. Six-model paired runs are in `results/ddinter2_atc_level1_seed43/AskUbuntu/`. GeneralConv, GINEConv, TransformerConv, and GENConv retain their original default trainer parameters for both seeds; their seed-42 results are in `results/ddinter2_atc_level1_seed42/AskUbuntu/`.

The edge-aware GATConv and GATv2Conv settings were selected using **seed-42 validation accuracy only**. GATConv uses 2 layers, dropout 0.1, learning rate 0.0005, weight decay 0.0001, 800 epochs and patience 200. GATv2Conv uses 3 layers, dropout 0.2, learning rate 0.0005, default weight decay, 800 epochs and patience 200. For a matched comparison, the seed-42 no-edge-text runs were retrained under the same selected settings. Both seed-42 conditions for GATConv are in `results/ddinter2_atc_level1_tuning/stable/AskUbuntu/`, and both conditions for GATv2Conv are in `results/ddinter2_atc_level1_tuning/three_layer/AskUbuntu/`. The original untuned seed-42 results remain available but must not be mixed with the matched results. Both seed-43 conditions use the selected parameters unchanged.
