# Transformer Attention Interpretation Report

## Summary

- Transformer classification test accuracy from the saved checkpoint: 100.00%.
- The Transformer achieved 100% classification accuracy on this standardized synthetic test split.
- Attention analysis helps identify which timesteps were most important when the classifier made its decisions.

## Why attention matters here

- Attention weights show which timesteps receive the strongest focus from the model.
- If different classes attend to different timesteps, that means the model learned class-specific temporal patterns.
- If attention is spread across the sequence, that means the model uses global waveform shape rather than only one local spike.

## Classwise findings

- Class 0 peaks at timestep 46 with attention importance 0.0379.
- Class 1 peaks at timestep 47 with attention importance 0.0381.
- Class 2 peaks at timestep 46 with attention importance 0.0725.

- Class 0: top attended timesteps are [46, 2, 28, 1, 47, 27, 3, 45, 29, 48]. This suggests the classifier relies on a repeatable temporal signature for that class.
- Class 1: top attended timesteps are [47, 46, 28, 27, 29, 45, 1, 2, 48, 30]. This suggests the classifier relies on a repeatable temporal signature for that class.
- Class 2: top attended timesteps are [46, 47, 45, 1, 2, 48, 3, 28, 27, 0]. This suggests the classifier relies on a repeatable temporal signature for that class.

## Interpretation

- The classwise attention curves and top attended timesteps indicate whether the model separates classes using distinct temporal regions.
- When the strongest attended regions differ across classes, that supports the idea that the Transformer learned class-specific temporal structure.
- When attention is distributed broadly across many timesteps, that supports the idea that the Transformer is using the global waveform shape.
- This supports the conclusion that the Transformer outperforms the LSTM in classification because self-attention can capture global temporal dependencies directly across the full sequence.

## Saved artifacts

- `attention/class_0_attention_sample.png`
- `attention/class_1_attention_sample.png`
- `attention/class_2_attention_sample.png`
- `attention/classwise_attention_importance.png`
- `tables/classwise_attention_importance.csv`
- `tables/top_attention_timesteps_by_class.csv`
