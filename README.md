# Detector de Objetos — YOLOv8 + Streamlit

Aplicação web que detecta objetos em imagens usando YOLOv8, sem necessidade de API key ou GPU.

## Como rodar localmente

```bash
pip install -r requirements.txt
streamlit run app.py
```

Na primeira execução o modelo `yolov8n.pt` (~6 MB) é baixado automaticamente.

## Estrutura

```
app.py                  # Interface Streamlit
requirements.txt        # Dependências
utils/
  detector.py           # Lógica de detecção (carregar modelo, inferência, desenho)
.streamlit/
  config.toml           # Tema escuro
```

## Modelos disponíveis (selecionável na sidebar)

| Modelo | Tamanho | Velocidade | Precisão |
|--------|---------|------------|----------|
| yolov8n | ~6 MB | ★★★ | ★★ |
| yolov8s | ~22 MB | ★★ | ★★★ |
| yolov8m | ~50 MB | ★ | ★★★★ |

Detecta **80 classes** do dataset COCO (pessoas, carros, animais, objetos domésticos, etc.).
