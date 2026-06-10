# B200 LiteLLM ↔ Hermes BrainMemoryProvider 연동 런북

OCI hermes/dodo 박스에서 NHN B200 박스의 LiteLLM 프록시로 가는 크로스 네트워크 배선,
연결 옵션 3가지, hermes 환경변수, 검증 curl, 롤백 절차를 정리한다.

> **핵심 안전 계약**: `B200_LITELLM_BASE_URL` 이 **unset/빈 문자열** 이면 `BrainMemoryProvider`
> 는 100% 로컬-퍼스트로 동작한다(임베딩/어드바이저리 호출 없음, 오늘과 byte-identical).
> 이 런북의 모든 작업은 이 변수를 **켜는** 것일 뿐이며, 언제든 **unset** 하면 즉시 롤백된다.

---

## 0. 실제 배포 상태 (2026-06-09, 옵션 3 적용 완료 · 라이브 검증됨)

| 항목 | 값 |
|---|---|
| 방식 | **옵션 3 — Cloudflare 터널** |
| 공개 엔드포인트 | `https://litellm.dodolabs.ai/v1` (no-key→401, key→200 확인) |
| Cloudflare 터널 | name `b200-litellm`, UUID `331adc58-16a1-4424-b207-314a13cce42b` (locally-managed) |
| DNS | `litellm` CNAME → `331adc58-16a1-4424-b207-314a13cce42b.cfargotunnel.com` (Proxied) |
| cloudflared | B200 박스 `~/bin/cloudflared` 2026.6.0, config `~/.cloudflared/config.yml`, creds `~/.cloudflared/<UUID>.json`(600), **tmux 세션 `cftunnel`** 로 상주 (서울 엣지 icn05/06, HTTP2+QUIC PASS) |
| master key | **로테이션됨** (`sk-zep-litellm-day2` → 강한 71자 랜덤). LiteLLM `config.yaml` `general_settings.master_key` 교체 + 재기동. 값은 시크릿 스토어/`~/.cache/b200cf/litellm_key`(600, 로컬)에만 존재 — **이 문서·git 에 평문 금지** |
| hermes 검증 | provider end-to-end: advisory 게이팅(`judged=5 gatedOut=3`), 임베딩 저장, 의미검색, 시크릿 마스킹 전부 공개 HTTPS 경로로 통과 |
| **OCI 배포** | dodo 컨테이너 `ax-zep-dodo-jaegyu` 가 override 이미지 `ax-sandbox-hermes:b200`(`FROM ax-sandbox-hermes:local` + 신규 2파일 COPY) + `--env-file ~/.b200.env`(B200 base/key) 로 재생성됨. **컨테이너 내부에서 OCI→Cloudflare→b200 embed/advisory 실호출 성공**, ax-ws `zep-jaegyu` 재연결 확인. 구 컨테이너 `ax-zep-dodo-jaegyu-prev-b200`(stopped) 롤백 보존. 코드는 `/home/opc/hermes-agent/plugins/memory/brain/` 에도 반영(향후 base 재빌드용). **주의**: `deploy-oci.sh` 가 `:local` 로 재빌드+재생성하면 override 가 사라지므로, 영구화하려면 fork repo 에 커밋 후 base 이미지에 포함시킬 것. |

> ⚠️ **Cloudflare Bot Fight Mode / 403 함의**: Cloudflare 프록시 엔드포인트는 기본 `Python-urllib/x.y`
> User-Agent 를 **HTTP 403** 으로 차단한다. `b200_client.py` 는 명시적 `User-Agent: hermes-brain/1.0`
> 헤더를 보내 이를 우회한다(`_post_json`). 다른 urllib 호출을 추가할 때도 UA 를 반드시 세팅할 것.

> 박스 재부팅 시 cloudflared 자동기동은 sudo(systemd)가 필요해 현재는 수동(tmux). vllm/litellm 과 동일한
> Manual recovery 정책. 재기동: `tmux new-session -d -s cftunnel '$HOME/bin/cloudflared tunnel --config $HOME/.cloudflared/config.yml run'`.

---

## 1. Live ground truth (2026-06-09 측정)

| 항목 | 값 |
|---|---|
| B200 박스 | `ZEP-DAY1`, NHN, 외부 IP `59.150.35.1` |
| SSH | `ssh zep_jaeg@59.150.35.1 -p 47801`  (키 `~/zep/b200/ZEP-DAY1_key`) |
| GPU | 16x B200 |
| LiteLLM 프록시 | `http://localhost:48080` (박스 내부 기준, `0.0.0.0` 바인딩이지만 **방화벽**) |
| 외부 노출 포트 | **SSH 47801 만** NAT 노출. LLM 포트(48080/49002/50092/49080)는 외부 도달 불가(외부에서 `000` 확인) |
| Auth 헤더 | `Authorization: Bearer <master_key>` (없으면 401). **2026-06-09 강한 키로 로테이션됨** — §0 참조 |
| hermes/dodo 박스 | OCI, 외부 IP `161.118.132.69` (Docker) |

### LiteLLM 에서 검증된 메모리 프리미티브 3종 (모두 :48080 경유 동작 확인)

| 용도 | 모델 | 엔드포인트 | 비고 |
|---|---|---|---|
| CHAT fast | `Qwen/Qwen3.5-35B-A3B` | `/v1/chat/completions` | reasoning-parser 사용. 추출은 **content-first**: `content` 가 비어있을 때만 `reasoning_content` 로 폴백(작은 max_tokens 시 Qwen quirk). reasoning 에 `{` 가 섞여 JSON 파싱을 깨므로 concat 금지. `max_model_len 16384` |
| CHAT quality (어드바이저리) | `Nemotron-Super-120B-NVFP4` | `/v1/chat/completions` | `response_format {"type":"json_object"}` 지원. 깨끗한 `{"results":[{id,importance,durable,rationale}]}` 반환. TP=2 라 느림. `max_model_len 8192` |
| EMBEDDINGS | `BAAI/bge-m3` | `/v1/embeddings` | 1024-dim float 벡터. LiteLLM :48080 및 직접 :49080 모두 동작 |

> **방화벽 함의**: 세 옵션 모두 트래픽을 **SSH(47801) 또는 Cloudflare** 위로 실어 나른다.
> raw 48080 포트를 인터넷에 직접 노출하지 않는다.

---

## 2. 연결 옵션 3가지

### 옵션 1 — Mac/로컬 SSH local-forward (개발/테스트 전용)

클라이언트(`b200_client.py`)를 영구 인프라 구축 전에 빠르게 검증할 때 사용.

```bash
# Mac 터미널에서 (foreground, -N = 명령 실행 없이 포워딩만)
ssh -i ~/zep/b200/ZEP-DAY1_key -p 47801 -N \
    -L 48080:localhost:48080 \
    zep_jaeg@59.150.35.1
```

그 다음 같은 Mac 에서:

```bash
export B200_LITELLM_BASE_URL=http://127.0.0.1:48080/v1
export B200_LITELLM_API_KEY=sk-zep-litellm-day2
```

→ 아래 [4. 검증 curl](#4-검증-curl-bearer-key-필요) 로 스모크 테스트.
이 옵션은 영구 인프라 없이 클라이언트 동작을 증명하는 용도다(세션 끝나면 끊김).

---

### 옵션 2 — 영구 SSH REVERSE 터널 (B200 박스 → OCI), autossh + systemd

**B200 박스가 OCI 로 dial-out** 해서 `b200:48080` 을 OCI localhost 에 노출한다.
OCI 가 B200 으로 접속하는 게 아니라 **B200 이 OCI 로 나간다**(B200 은 방화벽 뒤이므로
inbound 불가, outbound 만 가능 → reverse 가 정답).

#### 2-1. B200 박스에서 수동 검증(먼저 1회)

```bash
# B200 박스(59.150.35.1)에 SSH 접속한 상태에서 실행.
# <ociuser> 는 OCI hermes 박스의 SSH 계정으로 교체.
autossh -M 0 -N \
  -o ServerAliveInterval=30 \
  -o ServerAliveCountInterval=3 \
  -o ExitOnForwardFailure=yes \
  -R 48080:localhost:48080 \
  <ociuser>@161.118.132.69
```

OCI 박스에서 `curl -s localhost:48080/v1/models -H "Authorization: Bearer sk-zep-litellm-day2"`
가 응답하면 터널 정상.

#### 2-2. systemd 유닛으로 하드닝 (B200 박스)

`/etc/systemd/system/b200-litellm-reverse.service`:

```ini
[Unit]
Description=B200 LiteLLM reverse tunnel to OCI hermes
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
User=zep_jaeg
Environment=AUTOSSH_GATETIME=0
ExecStart=/usr/bin/autossh -M 0 -N \
  -o ServerAliveInterval=30 \
  -o ServerAliveCountInterval=3 \
  -o ExitOnForwardFailure=yes \
  -o StrictHostKeyChecking=accept-new \
  -i /home/zep_jaeg/.ssh/b200_to_oci_key \
  -R 48080:localhost:48080 \
  <ociuser>@161.118.132.69
Restart=always
RestartSec=10

[Install]
WantedBy=multi-user.target
```

```bash
# B200 박스에서
sudo systemctl daemon-reload
sudo systemctl enable --now b200-litellm-reverse.service
sudo systemctl status b200-litellm-reverse.service
```

- `Restart=always` / `RestartSec=10` / `AUTOSSH_GATETIME=0` → 끊겨도 자동 재연결.
- OCI 로 나가는 전용 SSH 키(`b200_to_oci_key`)를 쓴다(키는 B200 박스에만 둔다).

#### 2-3. OCI hermes 측 env

```
B200_LITELLM_BASE_URL=http://127.0.0.1:48080/v1
```

> **Docker 네트워킹 주의**: 컨테이너는 호스트의 `127.0.0.1` 에 직접 도달하지 못한다.
> - 이 hermes-agent 레포의 `docker-compose.yml` 은 **`network_mode: host`** 라서
>   컨테이너가 호스트 네트워크를 그대로 공유한다 → 컨테이너 안에서도 `http://127.0.0.1:48080/v1`
>   가 그대로 동작한다.
> - 만약 **bridge 네트워크**(예: OCI `docker compose -p ax-zep` dodo 스택)라면
>   `127.0.0.1` 대신 `host.docker.internal` 을 써야 한다. compose 서비스에
>   `extra_hosts: ["host.docker.internal:host-gateway"]` 를 추가하고,
>   컨테이너 내 URL 은 `http://host.docker.internal:48080/v1`.

---

### 옵션 3 — Cloudflare 터널 (cloudflared on B200) → `https://litellm.dodolabs.ai`

기존 `*.dodolabs.ai` 인프라와 일치. OCI 가 공개 HTTPS 엔드포인트를 그대로 쓰므로
`host.docker.internal` 트릭이 필요 없다(bridge/host 둘 다 OK).

#### 3-1. B200 박스에서 cloudflared 설정

```bash
# B200 박스에서
cloudflared tunnel login
cloudflared tunnel create b200-litellm
# → 터널 UUID 와 credentials json(~/.cloudflared/<UUID>.json) 생성됨

cloudflared tunnel route dns b200-litellm litellm.dodolabs.ai
```

`~/.cloudflared/config.yml`:

```yaml
tunnel: b200-litellm
credentials-file: /home/zep_jaeg/.cloudflared/<UUID>.json

ingress:
  - hostname: litellm.dodolabs.ai
    service: http://localhost:48080
  - service: http_status:404
```

#### 3-2. systemd 서비스 (B200 박스)

```bash
# cloudflared 가 systemd 유닛을 자동 설치해줌
sudo cloudflared service install
sudo systemctl enable --now cloudflared
sudo systemctl status cloudflared    # Restart=always 가 기본 포함
```

#### 3-3. OCI hermes 측 env

```
B200_LITELLM_BASE_URL=https://litellm.dodolabs.ai/v1
```

> **보안**: LiteLLM 이 이미 master key 를 강제한다(키 없으면 401). 따라서 Cloudflare
> 퍼블릭 엣지 노출은 허용 가능하다. 단,
> - `B200_LITELLM_API_KEY` (bearer 키)는 **반드시** OCI `.secrets.env` 안에만 두고
>   git/compose YAML/로그/`status` 액션에 절대 노출하지 않는다.
> - 심층 방어를 원하면 Cloudflare Access(service token / mTLS)를 엣지 앞단에 추가한다.

---

## 3. Hermes env 배선 (OCI)

### 3-1. `.secrets.env` (gitignored, OCI 박스에만 존재)

OCI hermes 박스의 compose 디렉터리에 `.secrets.env` 를 만들고 아래를 넣는다.
**옵션에 따라 `B200_LITELLM_BASE_URL` 한 줄만 다르다.**

```bash
# --- 필수: 켜는 스위치 (옵션별로 택1) ---
# 옵션 2 (reverse tunnel, network_mode: host):
B200_LITELLM_BASE_URL=http://127.0.0.1:48080/v1
# 옵션 2 (reverse tunnel, bridge 네트워크):
# B200_LITELLM_BASE_URL=http://host.docker.internal:48080/v1
# 옵션 3 (Cloudflare):
# B200_LITELLM_BASE_URL=https://litellm.dodolabs.ai/v1

# --- 필수: master key (절대 git/compose YAML 에 넣지 말 것) ---
B200_LITELLM_API_KEY=sk-zep-litellm-day2

# --- 선택: 기본값이 ground truth 와 일치하므로 생략 가능 ---
# B200_EMBED_MODEL=BAAI/bge-m3
# B200_QUALITY_MODEL=Nemotron-Super-120B-NVFP4
# B200_FAST_MODEL=Qwen/Qwen3.5-35B-A3B
# B200_MEMORY_EMBED_SEARCH=1            # base url 설정 시 기본 on (kill-switch: 0)
# B200_MEMORY_ADVISORY=1                # base url 설정 시 기본 on (kill-switch: 0)
# B200_MEMORY_SEM_WEIGHT=0.65           # 시맨틱 채널 가중치
# B200_ADVISORY_PROMOTE_THRESHOLD=0.5   # 어드바이저리 승격 임계
```

```bash
# .secrets.env 가 절대 커밋되지 않도록 (한 번만)
echo '.secrets.env' >> .gitignore
chmod 600 .secrets.env
```

### 3-2. compose passthrough → dodo/hermes 컨테이너

이 레포의 `docker-compose.yml` 은 `gateway` 서비스로 hermes 를 띄운다.
`.secrets.env` 를 `env_file` 로 주입한다(키를 YAML 평문에 쓰지 않는다).

`docker-compose.yml` 의 `gateway` (및 필요 시 `dashboard`) 서비스에 추가:

```yaml
services:
  gateway:
    # ...기존 설정 유지...
    env_file:
      - .secrets.env
    # bridge 네트워크라면 (host 모드면 불필요):
    # extra_hosts:
    #   - "host.docker.internal:host-gateway"
```

> 이 레포는 `network_mode: host` 이므로 `extra_hosts` 가 필요 없다.
> dodo 가 별도 bridge compose(`-p ax-zep`)로 돈다면 그쪽 dodo 서비스에 동일하게
> `env_file: [.secrets.env]` 와 `extra_hosts` 를 추가한다.

적용:

```bash
# OCI hermes 박스 compose 디렉터리에서
HERMES_UID=$(id -u) HERMES_GID=$(id -g) docker compose up -d
# 또는 dodo 스택이면:
# docker compose -p ax-zep up -d
```

---

## 4. 검증 curl (bearer key 필요)

연결 옵션에 따라 `BASE` 를 바꿔가며 실행한다.

```bash
# 옵션 1/2 (로컬/reverse tunnel):
BASE=http://127.0.0.1:48080
# 옵션 3 (Cloudflare):
# BASE=https://litellm.dodolabs.ai
KEY=sk-zep-litellm-day2
```

### 4-1. 임베딩 (bge-m3 → 1024-dim)

```bash
curl -s "$BASE/v1/embeddings" \
  -H "Authorization: Bearer $KEY" \
  -H "Content-Type: application/json" \
  -d '{"model":"BAAI/bge-m3","input":["hello"]}' \
  | python3 -c 'import sys,json; d=json.load(sys.stdin); print("dim =", len(d["data"][0]["embedding"]))'
# 기대 출력: dim = 1024
```

### 4-2. 어드바이저리 (Nemotron + json_object)

```bash
curl -s "$BASE/v1/chat/completions" \
  -H "Authorization: Bearer $KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "model":"Nemotron-Super-120B-NVFP4",
    "temperature":0,
    "max_tokens":256,
    "response_format":{"type":"json_object"},
    "messages":[
      {"role":"system","content":"You are a JSON generator. Output ONLY a JSON object with a results array."},
      {"role":"user","content":"Return {\"results\":[{\"id\":\"m1\",\"importance\":0.9,\"durable\":true,\"rationale\":\"design rule\"}]}"}
    ]
  }'
# 기대: 깨끗한 JSON 객체. TP=2 라서 수 초~수십 초 걸릴 수 있음.
```

### 4-3. fast tier (Qwen reasoning_content quirk 확인)

```bash
curl -s "$BASE/v1/chat/completions" \
  -H "Authorization: Bearer $KEY" \
  -H "Content-Type: application/json" \
  -d '{"model":"Qwen/Qwen3.5-35B-A3B","max_tokens":64,"messages":[{"role":"user","content":"ping"}]}' \
  | python3 -c 'import sys,json; m=json.load(sys.stdin)["choices"][0]["message"]; print(((m.get("reasoning_content") or "")+(m.get("content") or "")).strip())'
# content 가 비어도 reasoning_content 에서 텍스트가 나와야 정상.
```

### 4-4. Auth 음성 테스트 (키 없으면 401)

```bash
curl -s -o /dev/null -w "%{http_code}\n" "$BASE/v1/models"
# 기대: 401  (bearer 키 없이 접근 시)

curl -s -o /dev/null -w "%{http_code}\n" "$BASE/v1/models" -H "Authorization: Bearer $KEY"
# 기대: 200
```

### 4-5. 컨테이너 내부에서 검증 (배선 후)

```bash
# host 모드 컨테이너:
docker exec hermes curl -s -o /dev/null -w "%{http_code}\n" \
  http://127.0.0.1:48080/v1/models -H "Authorization: Bearer $KEY"
# bridge 모드 컨테이너:
# docker exec <dodo_container> curl -s -o /dev/null -w "%{http_code}\n" \
#   http://host.docker.internal:48080/v1/models -H "Authorization: Bearer $KEY"
# 기대: 200
```

### 4-6. provider status 액션으로 런타임 상태 확인

`BrainMemoryProvider` 의 `status` 액션은 (배선 후) 다음 키를 추가로 노출한다 —
**api key 는 절대 포함되지 않는다**:

```
b200: { enabled, host, embedSearch, advisory }
embedSearchEnabled, advisoryEnabled, embedModel, b200Enabled
```

`enabled: true` 이고 `host` 가 터널 호스트명이면 배선 성공.
`status` 응답에 `sk-zep` 문자열이 절대 나오면 안 된다(노출 시 즉시 롤백·키 로테이션).

---

## 5. 롤백 (즉시 로컬-퍼스트 복귀)

`B200_LITELLM_BASE_URL` 을 **unset/제거** 하면 `B200LiteLLMClient.from_env()` 가
`None` 을 반환하고, provider 는 임베딩/어드바이저리 호출을 전혀 하지 않는다.
동작은 **변경 전과 byte-identical**(로컬 lexical 검색 + 결정적 PageRank/signal-average 승격).

```bash
# OCI hermes 박스 compose 디렉터리에서
# 1) .secrets.env 에서 base url 줄 제거(또는 주석 처리)
sed -i.bak '/^B200_LITELLM_BASE_URL=/d' .secrets.env

# 2) 컨테이너 재시작
HERMES_UID=$(id -u) HERMES_GID=$(id -g) docker compose up -d
# (dodo 스택이면) docker compose -p ax-zep up -d
```

추가 kill-switch(클라이언트는 살아있되 기능만 끄기):

```
B200_MEMORY_EMBED_SEARCH=0   # 시맨틱 임베딩 검색만 off
B200_MEMORY_ADVISORY=0       # Nemotron 어드바이저리 승격 판정만 off
```

터널 자체 중단(선택):

```bash
# 옵션 2:  sudo systemctl disable --now b200-litellm-reverse.service   # (B200 박스)
# 옵션 3:  sudo systemctl disable --now cloudflared                    # (B200 박스)
```

### Fail-open 보장 (롤백이 안전한 이유)

1. **Config 레이어** — `B200_LITELLM_BASE_URL` unset → `from_env()` → `None` → 모든 호출
   사이트가 `if self._b200 ...` 로 게이트되어 스킵.
2. **Import 레이어** — `from .b200_client import B200LiteLLMClient` 가 `try/except` 로
   감싸져 있어 파일이 없거나 깨져도 provider import 자체가 실패하지 않음.
3. **Runtime 레이어** — `embed()` / `consolidation_advisory()` 가 모든 예외(URLError,
   HTTPError, timeout, JSON, 401 포함)를 잡아 `None` 반환 → 도달 가능하지만 실패하는
   B200 도 세션 중간에 조용히 로컬 경로로 degrade. timeout: embed ~10s, advisory ~90s.

세 레이어 중 어느 하나만으로도 오늘의 동작이 byte-identical 하게 보존된다.

---

## 6. 빠른 체크리스트

- [ ] 옵션 선택(1=테스트, 2=reverse tunnel, 3=Cloudflare)
- [ ] (옵션 2/3) B200 박스 systemd 유닛 enable & `status` 확인
- [ ] OCI `.secrets.env` 작성, `chmod 600`, `.gitignore` 등록
- [ ] compose `env_file: [.secrets.env]` (+ bridge 면 `extra_hosts`) 추가
- [ ] `docker compose up -d`
- [ ] curl 4-1/4-2/4-4 통과 (1024-dim, 깨끗한 JSON, 401↔200)
- [ ] 컨테이너 내부 4-5 가 200
- [ ] `status` 액션 `b200.enabled=true`, 응답에 `sk-zep` 미포함
- [ ] 롤백 리허설: base url unset → 로컬-퍼스트 복귀 확인
