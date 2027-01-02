section: Changed

- A beacon, shard, ally or enemy drawn over an own unit no longer removes it from the observation
  (`screen_self_*`, ladder / rich own-unit summaries, `sc2_cnn` layers, and the `screen_self_*` values rewards use).
  With nothing covered the observation is unchanged. No feature names or counts change.
- **Fresh and `--re-initialize` runs get this; saved policies do not.** It is recorded beside the weights as
  `"behaviours": ["own_units_on_top_v1"]`; a run saved without it is resumed, evaluated, played, scored and recorded
  as before. See "Own units under another unit" in `games/sc2/README.md`.
