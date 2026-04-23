# Detector de Objetos — YOLOv8 + Gemini

Aplicação web que detecta objetos em imagens usando **YOLOv8** (localmente, sem API) e descreve a cena usando o **Gemini** do Google. Faça upload de uma foto ou use a câmera — o modelo identifica os objetos, desenha bounding boxes e, opcionalmente, uma IA narra o que está acontecendo na imagem.

## Como rodar localmente

```bash
pip install -r requirements.txt
streamlit run app.py
```

Na primeira execução o modelo `yolov8n.pt` (~6 MB) é baixado automaticamente pelo `ultralytics`.

## Como obter a API key do Gemini (gratuita)

1. Acesse [aistudio.google.com/apikey](https://aistudio.google.com/apikey)
2. Faça login com uma conta Google
3. Clique em **Create API key** (associada a um projeto criado) e copie a chave

A chave **não é informada pela interface** — é lida de `st.secrets` ou variável de ambiente.

### Rodando localmente

Crie `.streamlit/secrets.toml` (já está no `.gitignore`):

```toml
GEMINI_API_KEY = "sua_chave_aqui"
```

Ou exporte como variável de ambiente antes de rodar:

```bash
export GEMINI_API_KEY="sua_chave_aqui"   # Linux/macOS
setx GEMINI_API_KEY "sua_chave_aqui"     # Windows (PowerShell: $env:GEMINI_API_KEY="...")
```

### Deploy no Streamlit Cloud

Em **Settings → Secrets**, adicione:

```toml
GEMINI_API_KEY = "sua_chave_aqui"
```

A detecção de objetos funciona 100% sem API key — só a análise narrativa da cena precisa dela. Se a key não estiver configurada, a app exibe um aviso discreto e desabilita a análise automaticamente.

## Stack

- **Streamlit** — interface web
- **ultralytics** — YOLOv8 rodando localmente (CPU ou GPU)
- **google-genai** — SDK oficial do Gemini
- **OpenCV** (headless) + **Pillow** — manipulação de imagem
- **pandas** — exibição tabular das detecções

## Interface

- **Sidebar**: API key do Gemini, toggle de análise por IA, slider de confiança mínima, seletor de modelo YOLO (nano / small / medium)
- **Área principal**: tabs para upload de arquivo ou foto pela câmera; imagem original lado a lado com a imagem anotada; tabela de detecções com confiança e bounding boxes; contagem por categoria; análise narrativa da cena gerada pelo Gemini; botão de download da imagem processada

## Estrutura

```
app.py                  # Interface Streamlit
requirements.txt        # Dependências
utils/
  detector.py           # YOLO: carregamento, inferência, desenho, sumário
  analyzer.py           # Gemini: cliente + prompt de descrição da cena
.streamlit/
  config.toml           # Tema escuro
```

## Modelos YOLO disponíveis

| Modelo | Tamanho | Velocidade | Precisão |
|--------|---------|------------|----------|
| yolov8n | ~6 MB | ★★★ | ★★ |
| yolov8s | ~22 MB | ★★ | ★★★ |
| yolov8m | ~50 MB | ★ | ★★★★ |

Detecta **80 classes** do dataset COCO (pessoas, carros, animais, objetos domésticos, etc.).

## Exemplo de execução

### Upload de Imagem e Detecção de Objetos
![Uploaded Image](static/ex1.png)

### Classificação de Categorias
![Categories Count](static/ex2.png)

### Análise da Cena

![Description Generation](static/ex3.png)
