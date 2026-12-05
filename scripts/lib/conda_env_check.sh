#!/usr/bin/env bash
# Validates conda environment completeness for the selected RIPPLE install mode.

ripple_file_sha256() {
    local path="$1"
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum "$path" | awk '{print $1}'
    elif command -v shasum >/dev/null 2>&1; then
        shasum -a 256 "$path" | awk '{print $1}'
    else
        python - <<PY
import hashlib
p = r'''$path'''
h = hashlib.sha256()
with open(p, "rb") as f:
    for chunk in iter(lambda: f.read(1024 * 1024), b""):
        h.update(chunk)
print(h.hexdigest())
PY
    fi
}

validate_conda_environment() {
    local gpu_mode="$1"
    local env_name="$2"
    local script_dir="$3"
    local stamp_file="${script_dir}/.ripple-env.stamp"
    local req_file=""
    local req_hash=""
    local stamp_hash=""
    local missing=()

    if [[ "$gpu_mode" == "gpu" ]]; then
        req_file="${script_dir}/requirements/requirements-gpu.txt"
    else
        req_file="${script_dir}/requirements/requirements-cpu.txt"
    fi

    if [[ -f "$req_file" ]]; then
        req_hash=$(ripple_file_sha256 "$req_file")
    fi
    if [[ -f "$stamp_file" ]]; then
        stamp_hash=$(awk -F= '/requirements_hash=/{print $2}' "$stamp_file" | tail -n1)
    fi

    # Everything the tracking server imports when it starts, checked in one
    # Python process (importing torch once is slow enough).
    local modules=(numpy scipy pandas tifffile cv2 trackpy torch mediapy psutil skimage)
    if [[ "$gpu_mode" == "gpu" ]]; then
        modules+=(torchvision)
    fi

    local check_output missing_text
    check_output="$(python "${script_dir}/scripts/lib/check_modules.py" "${modules[@]}" 2>/dev/null)" || true
    if [[ "${check_output}" == *"MISSING:"* ]]; then
        missing_text="$(printf '%s\n' "${check_output}" | sed -n 's/^MISSING: *//p' | tail -n 1)"
    else
        missing_text="${modules[*]}"  # no working Python in the environment
    fi
    read -r -a missing <<<"${missing_text}"

    # GPU mode needs a PyTorch build that can use this GPU and driver.
    if [[ "$gpu_mode" == "gpu" ]] && ! python "${script_dir}/scripts/lib/ensure_torch.py" --check >/dev/null 2>&1; then
        missing+=("torch-for-this-GPU")
    fi

    if [[ ${#missing[@]} -eq 0 ]]; then
        if [[ -n "$req_hash" && "$req_hash" == "$stamp_hash" ]]; then
            echo "  OK: Existing ${env_name} environment validated (fast path)"
            return 0
        fi
        if [[ -z "$stamp_hash" ]]; then
            # An environment from an older RIPPLE (or made by hand) may lack
            # packages this check does not import; install the requirements once.
            echo "  ! ${env_name} has not been checked against the requirements yet; installing them"
            return 2
        fi
        echo "  ! Requirements changed since last install; refreshing dependencies"
        return 2
    fi

    if [[ ${#missing[@]} -gt 0 ]]; then
        echo "  ! Incomplete ${env_name} environment; missing modules: ${missing[*]}"
        return 2
    fi

    echo "  ! Existing ${env_name} environment needs validation refresh"
    return 2
}

write_conda_env_stamp() {
    local gpu_mode="$1"
    local script_dir="$2"
    local stamp_file="${script_dir}/.ripple-env.stamp"
    local req_file=""
    if [[ "$gpu_mode" == "gpu" ]]; then
        req_file="${script_dir}/requirements/requirements-gpu.txt"
    else
        req_file="${script_dir}/requirements/requirements-cpu.txt"
    fi
    if [[ -f "$req_file" ]]; then
        {
            echo "requirements_hash=$(ripple_file_sha256 "$req_file")"
            echo "gpu_mode=${gpu_mode}"
            date -u +generated_utc=%Y-%m-%dT%H:%M:%SZ
        } > "$stamp_file"
    fi
}

repair_conda_environment() {
    local gpu_mode="$1"
    local script_dir="$2"
    pip install --upgrade pip wheel setuptools -q
    if [[ "$gpu_mode" == "gpu" && -f "${script_dir}/requirements/requirements-gpu.txt" ]]; then
        echo "  Installing GPU packages (this may take a few minutes)..."
        # Install a PyTorch build that matches this GPU and driver first; the
        # requirements below then treat torch as already satisfied.
        python "${script_dir}/scripts/lib/ensure_torch.py" --install || return 1
        pip install -r "${script_dir}/requirements/requirements-gpu.txt" -q
    else
        echo "  Installing CPU packages..."
        pip install -r "${script_dir}/requirements/requirements-cpu.txt" -q
    fi
    write_conda_env_stamp "$gpu_mode" "$script_dir"
}
