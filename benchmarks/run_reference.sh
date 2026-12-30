#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."

device=${1:-}
if [[ $device != cpu && $device != cuda ]]; then
    echo "Usage: $0 {cpu|cuda} [benchmark arguments...]" >&2
    exit 2
fi
shift

mkdir -p benchmarks/results
log="benchmarks/results/reference_$(date +%Y-%m-%d_%H%M%S).log"
if [[ -t 1 && -t 2 ]]; then
    export ONNX_ASR_BENCH_PROGRESS=1
fi
# Strip only the tqdm bar, since a warning can follow it on the same line.
exec > >(tee >(LC_ALL=C sed -uE 's/\r[^\r|]*[0-9]+%\|[^\r|]*\|[^\r[]*\[[^]]*\] *//g; /^$/d' >> "$log")) 2>&1
printf 'Log: %s\n' "$log"

# T-one overrides the default with --python 3.12.
export UV_PYTHON=3.14
run=(uv run --no-project --with psutil --with-editable '.[cpu,hub]')
printf '\n=== Reference benchmarks on %s ===\n' "$device"
reference=(python -m benchmarks.reference --slow-limit 100 "$@" --device "$device")
sherpa=(--with sherpa-onnx)
faster_whisper=(--with faster-whisper)
if [[ $device == cuda ]]; then
    run+=(--with nvidia-ml-py)
    faster_whisper+=(--with nvidia-cublas-cu12)
    sherpa=(--find-links https://k2-fsa.github.io/sherpa/onnx/cuda.html
            --with "${SHERPA_ONNX:-sherpa-onnx==2.0.4+cuda13.cudnn9.onnxruntime1.28.2}")
fi

failures=0
run_group() {
    local status
    "${run[@]}" "$@" || {
        status=$?
        if (( status == 130 || status == 143 )); then exit "$status"; fi
        printf 'Failed reference command (%s): %s\n' "$status" "$*" >&2
        failures=$((failures + 1))
    }
}

for lang in en ru; do
    run_group --with torch --with 'transformers>=5.27.1' "${reference[@]}" --group qwen --dataset "fleurs/$lang"
    run_group --with torch --with safetensors "${reference[@]}" --group tinyasr --dataset "fleurs/$lang"
    if [[ $device == cpu && -f models/reference/tinyasr-native/libtinyasr ]]; then
        run_group "${reference[@]}" --group tinyasr-native --dataset "fleurs/$lang"
    fi
    run_group --with 'nemo-toolkit[asr]>=3' --with 'torch>=2.15,<2.16' "${reference[@]}" --group nemo --dataset "fleurs/$lang"
    run_group --with torch --with transformers "${reference[@]}" --group whisper --dataset "fleurs/$lang"
    run_group "${faster_whisper[@]}" "${reference[@]}" --group faster-whisper --dataset "fleurs/$lang"
    run_group "${sherpa[@]}" "${reference[@]}" --group sherpa --dataset "fleurs/$lang"
done

run_group --with torch --with 'transformers>=5.27.1' "${reference[@]}" --group cohere --dataset fleurs/en
run_group --with funasr --with torch --with torchaudio --with onnx \
    "${reference[@]}" --group funasr --dataset fleurs/en
run_group --with 'transformers<5' --with torch --with torchaudio \
    --with hydra-core --with pyannote-core --with sentencepiece --with soundfile \
    "${reference[@]}" --group gigaam --dataset fleurs/ru
run_group --with 'crisperwhisper[transformers]' \
    "${reference[@]}" --group crisper --dataset fleurs/en
if [[ $device == cpu ]]; then
    run_group --python 3.12 --with git+https://github.com/voicekit-team/T-one.git \
        "${reference[@]}" --group tone --dataset fleurs/ru
fi

if (( failures )); then
    printf 'Failed reference commands: %d\n' "$failures" >&2
    exit 1
fi
