# API Reference

## Loading and configuration

::: onnx_asr.load_model
    options:
      heading_level: 3

::: onnx_asr.load_vad
    options:
      heading_level: 3

### Model names and types

::: onnx_asr.model_specs.AsrNames
    options:
      heading_level: 4

::: onnx_asr.model_specs.AsrTypeNames
    options:
      heading_level: 4

::: onnx_asr.model_specs.VadNames
    options:
      heading_level: 4

::: onnx_asr.model_specs.VadTypeNames
    options:
      heading_level: 4

### Session settings

::: onnx_asr.onnx.Provider
    options:
      heading_level: 4

::: onnx_asr.onnx.OnnxSessionOptions
    options:
      heading_level: 4

::: onnx_asr.manager.PreprocessorRuntimeConfig
    options:
      heading_level: 4
      show_signature: false
      merge_init_into_class: false
      inherited_members: false

::: onnx_asr.onnx.TensorRtProfile
    options:
      heading_level: 4

::: onnx_asr.onnx.TensorRtProfileShape
    options:
      heading_level: 4

::: onnx_asr.onnx.TensorRtOptions
    options:
      heading_level: 4
      members:
        - profile_min_shapes
        - profile_opt_shapes
        - profile_max_shapes

## Recognition and segmentation

::: onnx_asr.utils.SampleRates
    options:
      heading_level: 3

### Speech recognition

In the shared adapter signatures, `R` is the result for a whole recording:
`str` for text or [`TimestampedResult`][onnx_asr.asr.TimestampedResult] with timestamps.
`S` is the result for a segment: [`SegmentResult`][onnx_asr.adapters.SegmentResult]
or [`TimestampedSegmentResult`][onnx_asr.adapters.TimestampedSegmentResult], respectively.

::: onnx_asr.adapters.AsrAdapter
    options:
      heading_level: 4
      merge_init_into_class: false
      members: [supported_languages, max_audio_duration_s, recognize, recognize_segments]

::: onnx_asr.adapters.TimeSpans
    options:
      heading_level: 4

::: onnx_asr.adapters.RecognizeOptions
    options:
      heading_level: 4

::: onnx_asr.adapters.TextResultsAsrAdapter
    options:
      heading_level: 4
      merge_init_into_class: false
      inherited_members: false

Use [`recognize()`][onnx_asr.adapters.AsrAdapter.recognize] for text or
[`recognize_segments()`][onnx_asr.adapters.AsrAdapter.recognize_segments] for
text with segment boundaries.

::: onnx_asr.adapters.TimestampedResultsAsrAdapter
    options:
      heading_level: 4
      merge_init_into_class: false
      inherited_members: false

Use [`recognize()`][onnx_asr.adapters.AsrAdapter.recognize] for a whole recording or
[`recognize_segments()`][onnx_asr.adapters.AsrAdapter.recognize_segments] for
supplied intervals. Both return results with token-level details when available.

::: onnx_asr.asr.TimestampedResult
    options:
      heading_level: 4

### Voice activity detection

::: onnx_asr.adapters.VadAdapter
    options:
      heading_level: 4
      merge_init_into_class: false
      members: [segment, process]

::: onnx_asr.adapters.VadResult
    options:
      heading_level: 4
      show_signature: false
      members: [probabilities, duration, first_frame_time, frame_step, segment]

::: onnx_asr.vad.SegmentationOptions
    options:
      heading_level: 4

### VAD-assisted recognition

::: onnx_asr.adapters.SegmentResultsAsrAdapter
    options:
      heading_level: 4
      merge_init_into_class: false
      inherited_members:
        - recognize
      show_bases: false

::: onnx_asr.adapters.TimestampedSegmentResultsAsrAdapter
    options:
      heading_level: 4
      merge_init_into_class: false
      inherited_members: false
      show_bases: false

The timestamped adapter uses the same [recognition options][onnx_asr.adapters.SegmentResultsAsrAdapter.recognize].
Its `recognize()` yields [`TimestampedSegmentResult`][onnx_asr.adapters.TimestampedSegmentResult]
objects for one recording, or `(index, result)` pairs for a list of recordings.

::: onnx_asr.adapters.VadRecognizeOptions
    options:
      heading_level: 4
      show_signature: false
      merge_init_into_class: false
      inherited_members: false

::: onnx_asr.adapters.SegmentResult
    options:
      heading_level: 4

::: onnx_asr.adapters.TimestampedSegmentResult
    options:
      heading_level: 4

## Exceptions

::: onnx_asr.utils.ModelLoadingError
    options:
      heading_level: 3

::: onnx_asr.utils.AudioLoadingError
    options:
      heading_level: 3

::: onnx_asr.utils.AudioTooShortError
    options:
      heading_level: 3

::: onnx_asr.utils.AudioTooLongError
    options:
      heading_level: 3

::: onnx_asr.utils.LanguageNotSupportedError
    options:
      heading_level: 3
