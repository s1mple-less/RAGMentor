#!/usr/bin/env bash
# One-step setup for RAGMentor P6 on an Alibaba Cloud Linux/Ubuntu ECS instance.
# Safe: only touches /opt/ragmentor and systemd unit ragmentor.service; never modifies existing websites or Nginx configs.
set -euo pipefail

BASE_DIR="${BASE_DIR:-/opt/ragmentor}"
REPO_URL="${REPO_URL:-https://github.com/s1mple-less/RAGMentor.git}"
REPO_DIR="${BASE_DIR}/RAGMentor"
ASSETS_DIR="${BASE_DIR}/RAGAssets"
VENV_DIR="${BASE_DIR}/venv"
ENV_FILE="${BASE_DIR}/.env"
ASSETS_ARCHIVE="${1:-${BASE_DIR}/ragmentor-cloud-assets.tar.gz}"

echo "[1/5] Preparing directory ${BASE_DIR}..."
mkdir -p "${BASE_DIR}" "${ASSETS_DIR}"

if [ ! -d "${REPO_DIR}/.git" ]; then
  echo "[2/5] Cloning RAGMentor repository from ${REPO_URL}..."
  git clone "${REPO_URL}" "${REPO_DIR}"
else
  echo "[2/5] Updating existing RAGMentor repository..."
  git -C "${REPO_DIR}" pull --ff-only || true
fi

if [ -f "${ASSETS_ARCHIVE}" ]; then
  echo "[3/5] Extracting cloud assets from ${ASSETS_ARCHIVE}..."
  tar -xzf "${ASSETS_ARCHIVE}" -C "${ASSETS_DIR}"
else
  echo "[3/5] Archive ${ASSETS_ARCHIVE} not found; assuming ${ASSETS_DIR} is already populated."
fi

echo "[4/5] Setting up Python virtualenv & minimal dependencies..."
if [ ! -x "${VENV_DIR}/bin/python" ]; then
  python3 -m venv "${VENV_DIR}"
fi
"${VENV_DIR}/bin/pip" install --upgrade pip -i https://mirrors.aliyun.com/pypi/simple/
"${VENV_DIR}/bin/pip" install -r "${REPO_DIR}/course/p6/cloud/requirements-cloud.txt" -i https://mirrors.aliyun.com/pypi/simple/

if [ ! -f "${ENV_FILE}" ]; then
  cp "${REPO_DIR}/course/p6/cloud/cloud.env.example" "${ENV_FILE}"
  chmod 600 "${ENV_FILE}"
  echo ""
  echo ">>> Created ${ENV_FILE}. Please edit it and fill in your RAGMENTOR_LLM_API_KEY:"
  echo "    nano ${ENV_FILE}"
fi

echo "[5/5] Installing systemd service ragmentor.service..."
sed "s|/opt/ragmentor|${BASE_DIR}|g" "${REPO_DIR}/course/p6/cloud/ragmentor.service.example" \
  | sudo tee /etc/systemd/system/ragmentor.service >/dev/null
sudo systemctl daemon-reload
sudo systemctl enable ragmentor.service

if grep -q "sk-REPLACE_WITH_YOUR_KEY" "${ENV_FILE}"; then
  echo ""
  echo "Setup complete, waiting for your API key."
  echo "Next steps:"
  echo "  1) Edit ${ENV_FILE} and put your DashScope/SiliconFlow API key"
  echo "  2) sudo systemctl restart ragmentor.service"
  echo "  3) curl -s http://127.0.0.1:7860/api/health"
else
  sudo systemctl restart ragmentor.service
  echo "Waiting for RAGMentor server to start (loading E5 index)..."
  for i in $(seq 1 45); do
    if curl -fsS http://127.0.0.1:7860/api/health >/dev/null 2>&1; then
      echo "RAGMentor is UP:"
      curl -s http://127.0.0.1:7860/api/health
      echo ""
      break
    fi
    sleep 1
  done
fi
