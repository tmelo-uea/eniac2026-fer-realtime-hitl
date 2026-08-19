# Reconhecimento de Expressões Faciais em Tempo Real

Aplicação para detecção de expressões faciais usando YOLOv8, com backend em FastAPI e frontend em React + Vite.

O projeto suporta dois modos principais:

- WebRTC local: indicado para rodar backend e frontend na mesma máquina/rede.
- HTTP cloud: envia frames como imagem base64 para o endpoint `/predict`, útil para deploys em cloud.

## Estrutura

```text
tcc2/
|-- backend/
|   |-- main.py              # API FastAPI, WebRTC, WebSocket, feedback e dashboard
|   |-- best.pt              # modelo YOLOv8 treinado
|   |-- requirements.txt     # dependências Python
|   `-- run.bat              # atalho para iniciar o backend no Windows
|-- frontend/
|   |-- src/                 # aplicação React
|   |-- package.json         # dependências e scripts do frontend
|   |-- vite.config.ts       # Vite, proxy e HTTPS local opcional
|   `-- .env                 # configurações locais, não versionar
`-- README.md
```

## Pré-requisitos

Instale antes de começar:

- Python 3.10 ou superior
- Node.js 18 ou superior
- Git
- Webcam
- GPU NVIDIA com CUDA, opcional. Também funciona em CPU, mas é mais lento.

No Windows, use preferencialmente o PowerShell.

## 1. Clonar o projeto

```powershell
git clone https://github.com/pauloricf/tcc2.git
cd tcc2
```

Se o projeto já estiver na sua máquina, apenas entre na pasta:

```powershell
cd caminho\para\tcc2
```

## 2. Configurar o backend

Entre na pasta do backend:

```powershell
cd backend
```

Crie o ambiente virtual:

```powershell
python -m venv .venv
```

Ative o ambiente virtual:

```powershell
.\.venv\Scripts\activate
```

Atualize o `pip`:

```powershell
python -m pip install --upgrade pip
```

Instale as dependências:

```powershell
pip install -r requirements.txt
```

O arquivo `backend/best.pt` precisa existir, pois ele é o modelo carregado pela aplicação.

## 3. Configurar o frontend

Em outro terminal, volte para a raiz do projeto e entre no frontend:

```powershell
cd frontend
```

Instale as dependências:

```powershell
npm install
```

## 4. Rodar a aplicação localmente

Abra dois terminais.

Terminal 1, backend:

```powershell
cd backend
.\.venv\Scripts\activate
.\run.bat
```

Esse comando sobe a API em:

```text
http://localhost:8000
```

Terminal 2, frontend:

```powershell
cd frontend
npm run dev
```

Acesse no navegador:

```text
http://localhost:5173
```

## 5. Usar em outro dispositivo da mesma rede

Para acessar pelo celular ou por outro computador da mesma rede, descubra o IP da máquina que está rodando o projeto:

```powershell
ipconfig
```

Procure o campo `Endereço IPv4`, por exemplo:

```text
192.168.1.50
```

Depois acesse o frontend no outro dispositivo:

```text
http://192.168.1.50:5173
```

O backend já está configurado para aceitar origens de rede local, como `192.168.x.x`, `10.x.x.x` e `172.16.x.x` até `172.31.x.x`, nas portas `5173` e `5174`.

Não é necessário colocar IP fixo no `backend/run.bat`.

## 6. Câmera no navegador

Em `localhost`, o navegador normalmente permite usar a câmera mesmo com HTTP.

Em celular ou outro dispositivo da rede, alguns navegadores exigem HTTPS para liberar `getUserMedia`. Nesse caso, use uma destas opções:

- Rodar o frontend com HTTPS local usando certificados em `frontend/certs/`.
- Usar um deploy HTTPS para o frontend/backend.
- Testar diretamente no computador pelo `localhost`.

O Vite já procura automaticamente estes arquivos:

```text
frontend/certs/dev-cert.pfx
frontend/certs/dev-cert.pem
frontend/certs/dev-key.pem
```

Esses certificados são locais e não devem ser enviados ao GitHub.

## 7. Variáveis de ambiente do frontend

O frontend lê configurações pelo arquivo `frontend/.env`.

Exemplo para backend local:

```env
VITE_BACKEND_URL=http://localhost:8000
```

Exemplo para backend em cloud:

```env
VITE_API_BASE_URL=https://seu-backend.example.com
VITE_BACKEND_MODE=http
```

Modos aceitos:

```text
VITE_BACKEND_MODE=manual
VITE_BACKEND_MODE=webrtc
VITE_BACKEND_MODE=http
```

Se nenhuma URL for configurada, o frontend tenta escolher automaticamente:

- em HTTP local: usa `http://<host-atual>:8000`
- em HTTPS: usa `/api`, passando pelo proxy configurado no Vite

## 8. Variáveis de ambiente do backend

O backend também aceita variáveis opcionais:

```text
MODEL_PATH          caminho do modelo .pt
APP_DATA_DIR        pasta base para dados locais
DB_PATH             caminho do banco feedback.db
DATASET_DIR         pasta do dataset de feedback
FRONTEND_ORIGINS    origens extras separadas por vírgula
FRONTEND_ORIGIN_REGEX regex customizada para CORS
```

Exemplo:

```powershell
set MODEL_PATH=C:\modelos\best.pt
set APP_DATA_DIR=C:\tcc2-dados
.\run.bat
```

## 9. Endpoints principais

```text
GET  /health
POST /predict
POST /config
POST /feedback
GET  /model/classes
GET  /dashboard/stats
GET  /dashboard/confusion
GET  /dashboard/recent
POST /webrtc/offer
WS   /ws/detections
```

## 10. Comandos úteis

Verificar se o backend está vivo:

```powershell
curl http://localhost:8000/health
```

Gerar build do frontend:

```powershell
cd frontend
npm run build
```

Rodar preview do build:

```powershell
cd frontend
npm run preview
```

Verificar se o PyTorch detecta CUDA:

```powershell
cd backend
.\.venv\Scripts\activate
python -c "import torch; print(torch.cuda.is_available(), torch.version.cuda)"
```

## 11. Problemas comuns

Se a câmera não abrir:

- Verifique se outro programa está usando a webcam.
- Use `localhost` ou HTTPS.
- Confira as permissões de câmera do navegador.

Se o frontend não conectar no backend:

- Confirme que o backend está rodando em `http://localhost:8000`.
- Verifique se o firewall do Windows permitiu o Python/Uvicorn.
- Se estiver em outro dispositivo, use o IP atual da máquina no navegador.

Se o modelo não carregar:

- Confirme que `backend/best.pt` existe.
- Confirme que você iniciou o backend dentro da pasta `backend`.
- Se usar `MODEL_PATH`, confira se o caminho está correto.

Se CUDA não for detectado:

- Rode o comando de verificação do PyTorch.
- Confirme que o driver NVIDIA está instalado.
- Se necessário, reinstale o PyTorch com a versão CUDA adequada para sua máquina.
