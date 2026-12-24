# Installing NID Verify on a server by hand

Type these commands one at a time, in order, on the server. They do the same as `scripts/install-vps.sh`.

They assume the project is in `/var/www/nid-verification` and use the OCR engines `tesseract` (Tesseract 5) and
`orus` (Orus OCR), which need about 2 GB of memory, so the app is limited to 3 GB. Neither needs an account or an
approval. If your folder is different, change the path in every command.

`jonaki` (Jonaki 3), the third small engine, is optional: it needs a Hugging Face account that its author gave access
to (Step 2), so its steps are marked "optional". Orus and Jonaki are licensed for non-commercial use only (see the
README's licences); Tesseract is Apache 2.0.

Nothing here changes nginx. Node.js is installed only if the server has none (Step 2). Where things go:

| What | Where |
| --- | --- |
| Each engine's Python packages and models | `services/<engine>/.venv` and `services/<engine>/models` |
| Built API and web app | `backend/NidVerify.Api/bin/Release` and `frontend/dist` |
| Service account `nidverify` (Python 3.12, caches) | `/var/lib/nidverify` |
| uv | `/usr/local/bin/uv` |
| .NET 10 (only if the server has none) | `/usr/local/share/dotnet`, command `/usr/local/bin/dotnet` |
| The service | `/etc/systemd/system/nidverify-api.service` |

---

## Part 1: as your own user

### Step 1: Get the latest code

```bash
cd /var/www/nid-verification
sudo chown -R $USER: services backend frontend
git pull
```

(The `chown` gives the folders back to you for the pull; Step 7 gives them to the app again.)

If an earlier install made a `.vps` folder in the project, it is no longer used. Delete it:

```bash
sudo rm -rf /var/www/nid-verification/.vps
```

### Step 2: Check the server

```bash
node --version
npm --version
grep MemTotal /proc/meminfo
free -h
df -h /var/www
```

- `node` must be 20.19 or newer (or 22.12 or newer). If it says "command not found" or shows an older version,
  install Node.js as described below.
- The engines run one after the other. Tesseract and Orus need about 2 GB of memory and 3 GB of free disk together
  (Jonaki adds about 2 GB of disk).
- In `free -h`, look at the **available** column of the `Mem:` line: that is the memory the app can have without
  pushing your other services out. It decides which engines this server can run, and the limit in Step 14:

| `available` shows | OCR engines | Note |
| --- | --- | --- |
| 3 GB or more | `tesseract,orus` | used in this guide; add `jonaki` once you have access (Step 2) |
| 6 GB or more | `tesseract,orus,mineru` | MinerU needs about 5 GB and reads layout too; add its folder in Steps 9 and 10 |
| 8 GB or more | `tesseract,orus,paddleocr-vl` | PaddleOCR-VL needs about 7 GB |

#### Optional: Hugging Face access for Jonaki 3 (once)

Jonaki 3 is gated: its author must approve your account before it can be downloaded.

1. Log in at https://huggingface.co (create an account if needed).
2. Open https://huggingface.co/islamsidratul/jonaki-bangla-ocr-v3 and ask for access. Wait for the approval.
3. Create a token at https://huggingface.co/settings/tokens (type **Read**) and keep it for Step 10. It starts with
   `hf_`.

Without it, skip every step marked "Jonaki"; Tesseract and Orus do not need it.

#### Install Node.js (only if it is missing or too old)

This installs Node.js 22 with nvm, in your own home folder (`~/.nvm`). It changes nothing for the other services on
the server, and it is only needed to build the web app (Step 13); the running app does not use Node.js.

```bash
curl -fsSL -o /tmp/nvm-install.sh https://raw.githubusercontent.com/nvm-sh/nvm/v0.40.3/install.sh
bash /tmp/nvm-install.sh
source ~/.nvm/nvm.sh
nvm install 22
nvm alias default 22
```

Check it:

```bash
node --version
npm --version
```

`node` must now show `v22.` followed by numbers. In a new terminal it works without the `source` line.

#### System packages

The engines need these system packages. If one is missing, install it:

```bash
sudo apt-get install --no-install-recommends --no-upgrade curl git unzip build-essential libicu-dev openssl libgl1 libegl1 libgles2 libglib2.0-0 libgomp1 libsm6 libxext6 libxrender1 libfontconfig1 tesseract-ocr
```

(`--no-upgrade` leaves packages that are already installed at their version. `tesseract-ocr` is the Tesseract
engine itself.)

Check Tesseract:

```bash
tesseract --version
```

The first line must start with `tesseract 5` (Ubuntu 24.04 and Debian 12 have it).

### Step 3: Create the settings files

```bash
cp services/.env.example services/.env
cp backend/NidVerify.Api/.env.example backend/NidVerify.Api/.env
cp frontend/.env.example frontend/.env
```

Skip a line if that `.env` file already exists and you want to keep it.

Open each of these two files and set the OCR engine line:

```bash
nano services/.env
nano backend/NidVerify.Api/.env
```

In both files the line must be (with the engines this server can run, from Step 2):

```
OCR_ENGINES=tesseract,orus
```

(With access to Jonaki 3: `OCR_ENGINES=tesseract,orus,jonaki`.)

Save with Ctrl+O, Enter, then close with Ctrl+X.

### Step 4: Create the service account

```bash
sudo useradd --system --user-group --create-home --home-dir /var/lib/nidverify --shell /usr/sbin/nologin nidverify
```

If it says the user already exists, set its home instead:

```bash
sudo usermod --home /var/lib/nidverify nidverify
sudo mkdir -p /var/lib/nidverify
sudo chown nidverify: /var/lib/nidverify
```

Then, in both cases:

```bash
sudo chmod 750 /var/lib/nidverify
```

### Step 5: Install .NET 10

Check first whether the server already has it:

```bash
dotnet --list-sdks
```

If it shows a line starting with `10.`, skip to Step 6. Otherwise:

```bash
curl -fsSL -o /tmp/dotnet-install.sh https://dot.net/v1/dotnet-install.sh
sudo bash /tmp/dotnet-install.sh --channel 10.0 --install-dir /usr/local/share/dotnet
sudo ln -s /usr/local/share/dotnet/dotnet /usr/local/bin/dotnet
dotnet --list-sdks
```

### Step 6: Install uv

Skip this step if `uv --version` already works.

```bash
curl -fsSL -o /tmp/uv-install.sh https://astral.sh/uv/install.sh
sudo env UV_INSTALL_DIR=/usr/local/bin UV_NO_MODIFY_PATH=1 sh /tmp/uv-install.sh
uv --version
```

### Step 7: Give the project folders to the service account

```bash
sudo chown -R nidverify: /var/www/nid-verification/services /var/www/nid-verification/backend /var/www/nid-verification/frontend
sudo chmod 640 /var/www/nid-verification/backend/NidVerify.Api/.env
```

---

## Part 2: as the service account

### Step 8: Switch to the service account

```bash
sudo -u nidverify bash
```

Then set these, once:

```bash
export HOME=/var/lib/nidverify
export PATH=/usr/local/bin:/usr/bin:/bin
export UV_PYTHON_PREFERENCE=only-managed
export DOTNET_CLI_TELEMETRY_OPTOUT=1
export HF_HUB_DISABLE_TELEMETRY=1
```

Check that it can read the project:

```bash
ls /var/www/nid-verification/backend
```

(If it says "Permission denied", type `exit`, run `sudo chmod o+x /var/www`, and repeat this step.)

### Step 9: Install the Python packages

Four folders, the same four commands in each (optional Jonaki: a fifth folder, with one more command). Tesseract
needs no folder of its own: the package runs the `tesseract` command. If a folder already has a `.venv` from an earlier install, delete it
first (it points to the old Python): `rm -rf .venv` inside that folder.

The commands install the CPU version of PyTorch and leave out the large NVIDIA libraries.

**The package:**

```bash
cd /var/www/nid-verification/services/nidverify
uv venv --python 3.12 .venv
uv export --frozen --no-dev --no-hashes --no-emit-project --no-annotate --no-header | grep -Ev '^(nvidia-|cuda-|triton==)' > /tmp/nidverify-requirements.txt
uv pip install --python .venv/bin/python --no-deps --torch-backend cpu -r /tmp/nidverify-requirements.txt
```

**Face models:**

```bash
cd /var/www/nid-verification/services/face-engines
uv venv --python 3.12 .venv
uv export --frozen --no-dev --no-hashes --no-emit-project --no-annotate --no-header | grep -Ev '^(nvidia-|cuda-|triton==)' > /tmp/face-requirements.txt
uv pip install --python .venv/bin/python --no-deps --torch-backend cpu -r /tmp/face-requirements.txt
```

**Image quality:**

```bash
cd /var/www/nid-verification/services/image-quality
uv venv --python 3.12 .venv
uv export --frozen --no-dev --no-hashes --no-emit-project --no-annotate --no-header | grep -Ev '^(nvidia-|cuda-|triton==)' > /tmp/quality-requirements.txt
uv pip install --python .venv/bin/python --no-deps --torch-backend cpu -r /tmp/quality-requirements.txt
```

**Optional: Jonaki 3 (OCR)**, only with access (Step 2). PaddlePaddle, which it runs on, has no Linux arm64 build
on PyPI; the last command installs it from PaddlePaddle's own package site:

```bash
cd /var/www/nid-verification/services/ocr-jonaki
uv venv --python 3.12 .venv
uv export --frozen --no-dev --no-hashes --no-emit-project --no-annotate --no-header | grep -Ev '^(nvidia-|cuda-|triton==|paddlepaddle==)' > /tmp/jonaki-requirements.txt
uv pip install --python .venv/bin/python --no-deps --torch-backend cpu -r /tmp/jonaki-requirements.txt
uv pip install --python .venv/bin/python --no-deps --index-url https://www.paddlepaddle.org.cn/packages/stable/cpu/ paddlepaddle==3.4.0
```

**Orus OCR (OCR):**

```bash
cd /var/www/nid-verification/services/ocr-orus
uv venv --python 3.12 .venv
uv export --frozen --no-dev --no-hashes --no-emit-project --no-annotate --no-header | grep -Ev '^(nvidia-|cuda-|triton==)' > /tmp/orus-requirements.txt
uv pip install --python .venv/bin/python --no-deps --torch-backend cpu -r /tmp/orus-requirements.txt
```

For another engine from Step 2 (MinerU: `ocr-mineru`, PaddleOCR-VL: `ocr-paddleocr-vl`), run the four commands of
"Orus OCR" in its folder, with its own name in the two `/tmp/...-requirements.txt` paths.

### Step 10: Download the models

Each command downloads one worker's models (Orus's are small: about 8 MB). Each answers with a line starting
`{"ok": true`. If a download breaks off, run the same command again.

```bash
cd /var/www/nid-verification/services/face-engines
echo '{"command": "download"}' | .venv/bin/python -m app.cli
```

```bash
cd /var/www/nid-verification/services/image-quality
echo '{"command": "download"}' | .venv/bin/python -m app.cli
```

Tesseract's language files (English, Bangla and page orientation, about 30 MB), into
`services/ocr-tesseract/tessdata`:

```bash
bash /var/www/nid-verification/services/ocr-tesseract/scripts/fetch-tessdata.sh
```

It ends by listing `ben.traineddata`, `eng.traineddata` and `osd.traineddata`.

**Optional: Jonaki 3**, with your Hugging Face token from Step 2 (put your own after `HF_TOKEN=`). It is only used
for this download and is not stored:

```bash
cd /var/www/nid-verification/services/ocr-jonaki
export HF_TOKEN=hf_your_token
echo '{"command": "download"}' | .venv/bin/python -m app.cli
unset HF_TOKEN
```

If it answers "is gated on Hugging Face", your account has no access yet: skip it and come back after the approval.

```bash
cd /var/www/nid-verification/services/ocr-orus
echo '{"command": "download"}' | .venv/bin/python -m app.cli
```

### Step 11: Build the API

```bash
cd /var/www/nid-verification/backend/NidVerify.Api
dotnet build -c Release
```

It must end with `Build succeeded`.

### Step 12: Switch back to your own user

```bash
exit
```

---

## Part 3: as your own user again

### Step 13: Build the web app

Your Node.js may be in your own home folder, where the service account cannot run it, so you build it yourself.

```bash
cd /var/www/nid-verification/frontend
sudo chown -R $USER: /var/www/nid-verification/frontend
```

The build needs a certificate file (skip these two lines if `.cert/key.pem` already exists):

```bash
mkdir -p .cert
openssl req -x509 -newkey rsa:2048 -nodes -days 365 -subj /CN=localhost -keyout .cert/key.pem -out .cert/cert.pem
```

```bash
npm ci
npm run build
```

The result is in `frontend/dist`; nginx serves it from there. Make it readable and give the folder back:

```bash
chmod -R a+rX /var/www/nid-verification/frontend/dist
sudo chown -R nidverify: /var/www/nid-verification/frontend
```

### Step 14: Create the service

Check where `dotnet` really is:

```bash
readlink -f $(which dotnet)
```

It prints something like `/usr/local/share/dotnet/dotnet`. Use that folder (without the last `/dotnet`) in the
`ExecStart` and `DOTNET_ROOT` lines below if yours is different.

Open a new file:

```bash
sudo nano /etc/systemd/system/nidverify-api.service
```

Paste this, then save (Ctrl+O, Enter) and close (Ctrl+X):

```ini
[Unit]
Description=NID Verify: api
After=network.target
PartOf=nidverify.target

[Service]
User=nidverify
WorkingDirectory=/var/www/nid-verification/backend/NidVerify.Api
ExecStart=/usr/local/share/dotnet/dotnet /var/www/nid-verification/backend/NidVerify.Api/bin/Release/net10.0/NidVerify.Api.dll --urls http://127.0.0.1:5198
Restart=on-failure
RestartSec=10
NoNewPrivileges=true
PrivateTmp=true
MemoryMax=3G
CPUWeight=50
IOWeight=50
Nice=10
OOMScoreAdjust=500
Environment=HOME=/var/lib/nidverify
Environment=DOTNET_ROOT=/usr/local/share/dotnet
Environment=DOTNET_CLI_TELEMETRY_OPTOUT=1
Environment=ASPNETCORE_ENVIRONMENT=Production
Environment=PYTHON_TIMEOUT_SECONDS=3600
Environment=PATH=/usr/local/bin:/usr/bin:/bin
Environment=NIDVERIFY_MACHINE_MEMORY_GB=3
Environment=HF_HUB_DISABLE_TELEMETRY=1
Environment=MINERU_DEVICE=cpu
Environment=PADDLEOCR_VL_DEVICE=cpu
Environment=GLM_OCR_DEVICE=cpu
Environment=QWEN3VL_DEVICE=cpu
Environment=EASYOCR_GPU=false
Environment=CHANDRA_BACKEND=hf

[Install]
WantedBy=nidverify.target
```

The `MemoryMax`, `CPUWeight`, `IOWeight`, `Nice` and `OOMScoreAdjust` lines keep the app from slowing down or
crowding out your other services: it may use at most `MemoryMax`, gets less CPU when the server is busy, and is the
first to be stopped if memory runs out.

**`MemoryMax` and `NIDVERIFY_MACHINE_MEMORY_GB` must be the same number.** The app reads
`NIDVERIFY_MACHINE_MEMORY_GB` as the memory it has, and skips every engine that needs more. Choose them with the
engines from Step 2:

| Engines | `MemoryMax` | `NIDVERIFY_MACHINE_MEMORY_GB` |
| --- | --- | --- |
| `tesseract,orus` (with or without `jonaki`) | `3G` | `3` |
| with `mineru` | `6G` | `6` |
| with `paddleocr-vl` | `8G` | `8` (only on a server with more than 8 GB) |

The file above has the values for the first row. Keep `MemoryMax` below the `available` memory from Step 2.

Open a second file:

```bash
sudo nano /etc/systemd/system/nidverify.target
```

Paste this, save and close:

```ini
[Unit]
Description=NID Verify
Wants=nidverify-api.service

[Install]
WantedBy=multi-user.target
```

Start it, and have it start at boot:

```bash
sudo systemctl daemon-reload
sudo systemctl enable nidverify.target nidverify-api.service
sudo systemctl start nidverify.target
```

### Step 15: Check that it works

```bash
systemctl status nidverify-api
```

It must say `active (running)`. Press `q` to leave.

```bash
curl http://127.0.0.1:5198/api/health
```

The answer must contain `"ok":true`. The first time can take a minute. If it does not work, look at the log:

```bash
journalctl -u nidverify-api -n 50
```

#### If an engine says "skipped … needs about N GB of memory … this computer has M GB"

A card check then answers with `"status": "skipped"` for each engine and "No engine could read the card". The
"M GB" is not the server's memory: it is `NIDVERIFY_MACHINE_MEMORY_GB` in the service file, which is too small
for that engine.

See what the service has now:

```bash
systemctl show nidverify-api -p MemoryMax
systemctl cat nidverify-api | grep MEMORY
grep MemTotal /proc/meminfo
```

Open the service file:

```bash
sudo nano /etc/systemd/system/nidverify-api.service
```

Set `MemoryMax` and `NIDVERIFY_MACHINE_MEMORY_GB` to the row of the table in Step 14 for your engines, for
example for `tesseract,orus`:

```ini
MemoryMax=3G
Environment=NIDVERIFY_MACHINE_MEMORY_GB=3
```

Save and close, then load it and restart:

```bash
sudo systemctl daemon-reload
sudo systemctl restart nidverify.target
```

If the server has less memory available than the engines need (see the table in Step 2), take those engines out
of `OCR_ENGINES` in `backend/NidVerify.Api/.env` instead (for example `OCR_ENGINES=tesseract,orus`), and restart. Raising the numbers above what the server has
does not help: the engine then runs out of memory and is stopped while reading.

If you installed with `scripts/install-vps.sh`, it writes these lines itself. To change them, run it again with the
limit, for example `sudo MEMORY_MAX=3G bash scripts/install-vps.sh`, and answer `n` to the steps you do not need.

---

## Step 16 (optional): Publish it with your nginx

Nothing above changed nginx. To open the app in a browser, add a site to your nginx. Create the file:

```bash
sudo nano /etc/nginx/sites-available/nidverify
```

Paste this, and change `nid.example.com` and the two certificate lines to your own:

```nginx
server {
    listen 443 ssl;
    server_name nid.example.com;
    ssl_certificate     /etc/letsencrypt/live/nid.example.com/fullchain.pem;
    ssl_certificate_key /etc/letsencrypt/live/nid.example.com/privkey.pem;

    root /var/www/nid-verification/frontend/dist;
    client_max_body_size 32m;

    location / {
        try_files $uri $uri/ /index.html;
    }

    location /api/ {
        proxy_pass http://127.0.0.1:5198;
        proxy_set_header Host localhost;
        proxy_set_header Authorization "";
        proxy_http_version 1.1;
        proxy_request_buffering off;
        proxy_max_temp_file_size 0;
        proxy_read_timeout 3600s;
        proxy_send_timeout 600s;
    }
}
```

Turn it on, test, and reload nginx:

```bash
sudo ln -s /etc/nginx/sites-available/nidverify /etc/nginx/sites-enabled/nidverify
sudo nginx -t
sudo systemctl reload nginx
```

Notes:

- It must be HTTPS: the browser allows the camera (live check) only on HTTPS pages.
- The app has no login and handles ID cards. To add a password, run
  `sudo htpasswd -c /etc/nginx/nidverify.htpasswd admin` and add these two lines inside `server { }`:
  `auth_basic "NID Verify";` and `auth_basic_user_file /etc/nginx/nidverify.htpasswd;`
- Do not open port 5198 in the firewall.

---

## Everyday commands

| What | Command |
| --- | --- |
| Status | `systemctl status nidverify-api` |
| Live log | `journalctl -u nidverify-api -f` |
| Restart (after changing `backend/NidVerify.Api/.env`) | `sudo systemctl restart nidverify.target` |
| Stop | `sudo systemctl stop nidverify.target` |
| Start | `sudo systemctl start nidverify.target` |

**Update to a new version:** Step 1, Step 7, Steps 8 and 9 (only if packages changed), Step 11, Step 12, Step 13,
then `sudo systemctl restart nidverify.target`.

**Add another OCR engine** (for example `jonaki`, folder `services/ocr-jonaki`): add it to `OCR_ENGINES`
in both `.env` files (Step 3), then do Steps 8, 9 and 10 for its folder, Step 12, and restart.

## Remove everything

```bash
sudo systemctl stop nidverify.target
sudo systemctl disable nidverify.target nidverify-api.service
sudo rm /etc/systemd/system/nidverify-api.service
sudo rm /etc/systemd/system/nidverify.target
sudo systemctl daemon-reload
sudo userdel nidverify
sudo rm -rf /var/lib/nidverify
cd /var/www/nid-verification
sudo bash scripts/clean.sh
```

(`clean.sh` lists what it will delete in the project folder and asks before deleting. `/usr/local/bin/uv` and
`/usr/local/share/dotnet` can stay for other uses, or be deleted with `sudo rm`.)

---

## All commands, in order

The same steps as above without the explanations, for the engines `tesseract,orus` with a 3 GB limit, and
the project in `/var/www/nid-verification`. Skip the lines for things the server already has (Node.js 22, .NET 10,
uv, the `nidverify` account). Where it says `nano`, make the change described in that step, save with Ctrl+O, Enter,
and close with Ctrl+X.

**As your own user:**

```bash
cd /var/www/nid-verification
sudo chown -R $USER: services backend frontend
git pull
sudo rm -rf /var/www/nid-verification/.vps

node --version
grep MemTotal /proc/meminfo
df -h /var/www

curl -fsSL -o /tmp/nvm-install.sh https://raw.githubusercontent.com/nvm-sh/nvm/v0.40.3/install.sh
bash /tmp/nvm-install.sh
source ~/.nvm/nvm.sh
nvm install 22
nvm alias default 22

sudo apt-get install --no-install-recommends --no-upgrade curl git unzip build-essential libicu-dev openssl libgl1 libegl1 libgles2 libglib2.0-0 libgomp1 libsm6 libxext6 libxrender1 libfontconfig1 tesseract-ocr

cp services/.env.example services/.env
cp backend/NidVerify.Api/.env.example backend/NidVerify.Api/.env
cp frontend/.env.example frontend/.env
nano services/.env
nano backend/NidVerify.Api/.env

sudo useradd --system --user-group --create-home --home-dir /var/lib/nidverify --shell /usr/sbin/nologin nidverify
sudo chmod 750 /var/lib/nidverify

curl -fsSL -o /tmp/dotnet-install.sh https://dot.net/v1/dotnet-install.sh
sudo bash /tmp/dotnet-install.sh --channel 10.0 --install-dir /usr/local/share/dotnet
sudo ln -s /usr/local/share/dotnet/dotnet /usr/local/bin/dotnet

curl -fsSL -o /tmp/uv-install.sh https://astral.sh/uv/install.sh
sudo env UV_INSTALL_DIR=/usr/local/bin UV_NO_MODIFY_PATH=1 sh /tmp/uv-install.sh

sudo chown -R nidverify: /var/www/nid-verification/services /var/www/nid-verification/backend /var/www/nid-verification/frontend
sudo chmod 640 /var/www/nid-verification/backend/NidVerify.Api/.env

sudo -u nidverify bash
```

In both `nano` files, the line is `OCR_ENGINES=tesseract,orus`.

**As the service account** (after `sudo -u nidverify bash`):

```bash
export HOME=/var/lib/nidverify
export PATH=/usr/local/bin:/usr/bin:/bin
export UV_PYTHON_PREFERENCE=only-managed
export DOTNET_CLI_TELEMETRY_OPTOUT=1
export HF_HUB_DISABLE_TELEMETRY=1

cd /var/www/nid-verification/services/nidverify
uv venv --python 3.12 .venv
uv export --frozen --no-dev --no-hashes --no-emit-project --no-annotate --no-header | grep -Ev '^(nvidia-|cuda-|triton==)' > /tmp/nidverify-requirements.txt
uv pip install --python .venv/bin/python --no-deps --torch-backend cpu -r /tmp/nidverify-requirements.txt

cd /var/www/nid-verification/services/face-engines
uv venv --python 3.12 .venv
uv export --frozen --no-dev --no-hashes --no-emit-project --no-annotate --no-header | grep -Ev '^(nvidia-|cuda-|triton==)' > /tmp/face-requirements.txt
uv pip install --python .venv/bin/python --no-deps --torch-backend cpu -r /tmp/face-requirements.txt
echo '{"command": "download"}' | .venv/bin/python -m app.cli

cd /var/www/nid-verification/services/image-quality
uv venv --python 3.12 .venv
uv export --frozen --no-dev --no-hashes --no-emit-project --no-annotate --no-header | grep -Ev '^(nvidia-|cuda-|triton==)' > /tmp/quality-requirements.txt
uv pip install --python .venv/bin/python --no-deps --torch-backend cpu -r /tmp/quality-requirements.txt
echo '{"command": "download"}' | .venv/bin/python -m app.cli

bash /var/www/nid-verification/services/ocr-tesseract/scripts/fetch-tessdata.sh

cd /var/www/nid-verification/services/ocr-orus
uv venv --python 3.12 .venv
uv export --frozen --no-dev --no-hashes --no-emit-project --no-annotate --no-header | grep -Ev '^(nvidia-|cuda-|triton==)' > /tmp/orus-requirements.txt
uv pip install --python .venv/bin/python --no-deps --torch-backend cpu -r /tmp/orus-requirements.txt
echo '{"command": "download"}' | .venv/bin/python -m app.cli

cd /var/www/nid-verification/backend/NidVerify.Api
dotnet build -c Release

exit
```

**Optional, only with access to Jonaki 3:** run these too, before the `exit` above (still as the service account).
Then add `jonaki` to `OCR_ENGINES` in both `.env` files and restart:

```bash
cd /var/www/nid-verification/services/ocr-jonaki
uv venv --python 3.12 .venv
uv export --frozen --no-dev --no-hashes --no-emit-project --no-annotate --no-header | grep -Ev '^(nvidia-|cuda-|triton==|paddlepaddle==)' > /tmp/jonaki-requirements.txt
uv pip install --python .venv/bin/python --no-deps --torch-backend cpu -r /tmp/jonaki-requirements.txt
uv pip install --python .venv/bin/python --no-deps --index-url https://www.paddlepaddle.org.cn/packages/stable/cpu/ paddlepaddle==3.4.0
export HF_TOKEN=hf_your_token
echo '{"command": "download"}' | .venv/bin/python -m app.cli
unset HF_TOKEN
```

**As your own user again:**

```bash
cd /var/www/nid-verification/frontend
sudo chown -R $USER: /var/www/nid-verification/frontend
mkdir -p .cert
openssl req -x509 -newkey rsa:2048 -nodes -days 365 -subj /CN=localhost -keyout .cert/key.pem -out .cert/cert.pem
npm ci
npm run build
chmod -R a+rX /var/www/nid-verification/frontend/dist
sudo chown -R nidverify: /var/www/nid-verification/frontend

sudo nano /etc/systemd/system/nidverify-api.service
sudo nano /etc/systemd/system/nidverify.target
sudo systemctl daemon-reload
sudo systemctl enable nidverify.target nidverify-api.service
sudo systemctl start nidverify.target

systemctl status nidverify-api
curl http://127.0.0.1:5198/api/health
journalctl -u nidverify-api -n 50
```

Paste the two files from Step 14 into the two `nano` windows. `nidverify-api.service` must have `MemoryMax=3G` and
`Environment=NIDVERIFY_MACHINE_MEMORY_GB=3`.

**Fix "skipped … needs about N GB … this computer has M GB" on a running install:**

```bash
systemctl cat nidverify-api | grep MEMORY
grep MemTotal /proc/meminfo
sudo nano /etc/systemd/system/nidverify-api.service
sudo systemctl daemon-reload
sudo systemctl restart nidverify.target
curl http://127.0.0.1:5198/api/health
```

In the `nano` window, set `MemoryMax=3G` and `Environment=NIDVERIFY_MACHINE_MEMORY_GB=3` (for `tesseract,orus`; other
engines: the table in Step 14).
