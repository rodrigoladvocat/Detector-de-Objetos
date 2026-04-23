from google import genai
from google.genai import types


def create_client(api_key: str) -> genai.Client:
    print("Criando cliente Gemini...")
    return genai.Client(api_key=api_key)


def _format_objects(detected_objects: list[dict]) -> str:
    if not detected_objects:
        return "(nenhum objeto detectado)"
    lines = []
    for obj in detected_objects:
        name = obj.get("Objeto") or obj.get("classe") or obj.get("class")
        conf = obj.get("Confiança") or obj.get("confiança") or obj.get("confidence")
        lines.append(f"- {name} ({conf})")
    return "\n".join(lines)


def analyze_scene(client: genai.Client, detected_objects: list[dict]) -> str:
    objects_text = _format_objects(detected_objects)

    prompt = f"""Você é um assistente de visão computacional. Recebeu os resultados de uma detecção de objetos em uma imagem.

Objetos detectados:
{objects_text}

Com base nesses objetos:
1. Descreva a cena de forma natural e narrativa em português brasileiro (2-3 frases)
2. Faça inferências sobre o contexto: tipo de ambiente, possível atividade, momento do dia
3. Aponte um detalhe curioso ou observação interessante

Seja conciso. Não liste os objetos — descreva como um humano descreveria ao olhar a foto."""

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=0.7,
            max_output_tokens=2000,
            thinking_config=types.ThinkingConfig(
                thinking_budget=1000
            )
        )
    )
    
    print("Resposta bruta do Gemini: ", response)
    return response.text
