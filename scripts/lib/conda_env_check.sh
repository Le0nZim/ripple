#!/usr/bin/env bash
# Validates the ripple-env conda environment against requirements/requirements.txt.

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

# Everything the tracking engine imports, checked in one Python process.
RIPPLE_REQUIRED_MODULES=(numpy scipy tifffile cv2 mediapy psutil skimage PIL)

ripple_requirements_file() {
    echo "$1/requirements/requirements.txt"
}

validate_conda_environment() {
    local env_name="$1"
    local script_dir="$2"
    local stamp_file="${script_dir}/.ripple-env.stamp"
    local req_file
    req_file="$(ripple_requirements_file "$script_dir")"
    local req_hash=""
    local stamp_hash=""
    local missing=()

    if [[ -f "$req_file" ]]; then
        req_hash=$(ripple_file_sha256 "$req_file")
    fi
    if [[ -f "$stamp_file" ]]; then
        stamp_hash=$(awk -F= '/requirements_hash=/{print $2}' "$stamp_file" | tail -n1)
    fi

    local check_output missing_text
    check_output="$(python "${script_dir}/scripts/lib/check_modules.py" "${RIPPLE_REQUIRED_MODULES[@]}" 2>/dev/null)" || true
    if [[ "${check_output}" == *"MISSING:"* ]]; then
        missing_text="$(printf '%s\n' "${check_output}" | sed -n 's/^MISSING: *//p' | tail -n 1)"
    else
        missing_text="${RIPPLE_REQUIRED_MODULES[*]}"  # no working Python in the environment
    fi
    read -r -a missing <<<"${missing_text}"

    if [[ ${#missing[@]} -gt 0 ]]; then
        echo "  ! Incomplete ${env_name} environment; missing modules: ${missing[*]}"
        return 2
    fi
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
}

write_conda_env_stamp() {
    local script_dir="$1"
    local stamp_file="${script_dir}/.ripple-env.stamp"
    local req_file
    req_file="$(ripple_requirements_file "$script_dir")"
    if [[ -f "$req_file" ]]; then
        {
            echo "requirements_hash=$(ripple_file_sha256 "$req_file")"
            date -u +generated_utc=%Y-%m-%dT%H:%M:%SZ
        } > "$stamp_file"
    fi
}

repair_conda_environment() {
    local script_dir="$1"
    pip install --upgrade pip wheel setuptools -q
    echo "  Installing Python packages..."
    pip install -r "$(ripple_requirements_file "$script_dir")" -q || return 1
    write_conda_env_stamp "$script_dir"
}

# RIPPLE versions with a GPU mode installed PyTorch (gigabytes with CUDA) and
# trackpy. RIPPLE no longer uses them; say how to free the space.
note_unused_packages() {
    local leftovers
    leftovers="$(python -c 'import importlib.util as u; print(" ".join(m for m in ("torch", "torchvision", "trackpy") if u.find_spec(m)))' 2>/dev/null)" || return 0
    if [[ -n "$leftovers" ]]; then
        echo "  Note: RIPPLE no longer uses ${leftovers// /, }. To free disk space:"
        echo "        conda run -n ripple-env pip uninstall -y ${leftovers}"
    fi
}
