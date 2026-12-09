# Local deployment

Keep both processes on loopback. The launchers require no cloud service. The API validates local checkpoint weights and the dashboard uses only the local API. The API and dashboard are intended for a trusted local user.

## Windows PowerShell

From the repository root, install the locked CPU API environment. The server and dashboard can use separate environments.

```powershell
$env:UV_PROJECT_ENVIRONMENT = '.venv-serving'
uv sync --locked --extra inference --extra server --extra dev
.\.venv-serving\Scripts\python.exe -m specforge.api --device cpu
```

In another terminal:

```powershell
$env:UV_PROJECT_ENVIRONMENT = '.venv-dashboard'
uv sync --locked --extra dashboard
.\.venv-dashboard\Scripts\python.exe -m streamlit run dashboard.py
```

Open `http://127.0.0.1:8501`. The dashboard defaults to `http://127.0.0.1:8000`. Use `SPECFORGE_API` to select another loopback port. The API readiness and runtime endpoints expose lazy loading status.

Place the pinned local assets under `models/tokenizers/SmolLM2-360M` and the optional `SmolLM2-135M` directory. A server-side index is optional. Pass its path and expected SHA-256 together, for example:

```powershell
$index = 'results/phase7-v1/external.sfi'
$sha = (Get-FileHash $index -Algorithm SHA256).Hash.ToLower()
.\.venv-serving\Scripts\python.exe -m specforge.api --device cpu --index $index --index-sha256 $sha
```

For the validated Windows CUDA runtime keep the existing pinned `.venv-cuda` PyTorch stack. Export just the web dependencies without replacing Torch.

```powershell
uv export --locked --extra server --extra dev --no-emit-project --output-file results/phase8-server.txt
uv pip install --python .venv-cuda/Scripts/python.exe -r results/phase8-server.txt
.\.venv-cuda\Scripts\python.exe -m specforge.api --device cuda --index $index --index-sha256 $sha
```

The CLI keeps CPU BF16 or CUDA FP16 explicit and accepts `--queue`, `--reserve-mib`, `--model-root`, and `--port`. Use a fresh API process to switch devices. On Linux substitute `.venv-serving/bin/python` and `.venv-dashboard/bin/python` and use `sha256sum` for a configured index. [API](api.md) · [Dashboard](dashboard.md)

## Deployment security

Bind the API and dashboard to loopback for a trusted local user. The service bounds request sizes and queue capacity and provides cooperative cancellation. It has no authentication, TLS termination, public rate limiting or multi-tenant isolation. [Release limitations](limitations.md)
