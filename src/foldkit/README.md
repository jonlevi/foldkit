|||
|---|-----------------------------|
| S | number of seeds             |
| D | number of diffusion samples |
| C | number of chains            |
| A | number of atoms             |
| T | number of tokens            |
---
### data.json:
| key         | dtype | shape |
|-------------|-------|-------|
| name        | T     | ()    |
| seeds       | int64 | (S,)  |
| samples     | int64 | (D,)  |
| sequences   | T     | (C,)  |
| target_name | T     | ()    |
| sha256      | T     | ()    |
---
### model.cif: (_atom_site.)
| key             | dtype  | shape |
|-----------------|--------|-------|
| group_PDB       | S4/S6  | (A,)  |
| type_symbol     | S1+    | (A,)  |
| label_atom_id   | S1+    | (A,)  |
| label_comp_id   | S1+    | (A,)  |
| label_asym_id   | S1+    | (A,)  |
| label_entity_id | uint16 | (A,)  |
| auth_seq_id     | uint16 | (A,)  |
---
### confidences.json:
| key             | dtype   | shape        |
|-----------------|---------|--------------|
| atom_chain_ids  | S       | (A,)         |
| atom_plddts     | float32 | (S, D, A)    |
| contact_probs   | float32 | (S, T, T)    |
| pae             | float32 | (S, D, T, T) |
| token_chain_ids | S       | (T,)         |
| token_res_ids   | uint16  | (T,)         |
---
### summary_confidences.json:
| key                 | dtype   | shape        |
|---------------------|---------|--------------|
| chain_ids           | S       | (C,)         |
| chain_iptm          | float32 | (S, D, C)    |
| chain_pair_iptm     | float32 | (S, D, C, C) |
| chain_pair_pae_min  | float32 | (S, D, C, C) |
| chain_ptm           | float32 | (S, D, C)    |
| fraction_disordered | float32 | (S, D)       |
| has_clash           | float32 | (S, D)       |
| iptm                | float32 | (S, D)       |
| ptm                 | float32 | (S, D)       |
| ranking_score       | float32 | (S, D)       |
---
### ranking_scores.csv:
| key           | dtype   | shape  |
|---------------|---------|--------|
| ranking_score | float64 | (S, D) |
---
| release | mmCIF | JSON version |
|---------|-------|--------------|
| 3.0.0   | 3.0.0 | 1            |
| 3.0.1   | 3.0.0 | 2            |
| 3.0.2   | 3.0.2 | 4            |
| 3.0.3   | 3.0.2 | 4            |
| 3.0.4   | 3.0.2 | 4            |
| 3.0.5   | 3.0.5 | 4            |
