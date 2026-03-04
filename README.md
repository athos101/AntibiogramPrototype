# Circle Detector — Django + SQLite3

Aplicação Django local para detecção de círculos em imagens via **OpenCV HoughCircles**.  
A rota `POST /detect-circles/` é compatível com o cliente Flutter (multipart `image` → JSON `{ image, circles_found, message }`).

---

## Estrutura

```
circle_detector/           ← raiz do projeto
├── manage.py
├── requirements.txt
├── db.sqlite3             ← criado após migrate
│
├── circle_detector/       ← pacote de configuração
│   ├── settings.py
│   ├── urls.py
│   └── wsgi.py
│
└── detector/              ← app principal
    ├── apps.py
    ├── admin.py
    ├── models.py          ← Model Detection
    ├── services.py        ← lógica HoughCircles (isolada)
    ├── views.py           ← IndexView, DetectCirclesView, DetectionDetailView
    ├── urls.py
    ├── migrations/
    │   └── 0001_initial.py
    └── templates/
        └── detector/
            └── index.html
```

---

## Instalação e execução

```bash
# 1. Instalar dependências
pip install -r requirements.txt

# 2. Criar o banco de dados
python manage.py migrate

# 3. (Opcional) Criar superusuário para o /admin/
python manage.py createsuperuser

# 4. Iniciar o servidor
python manage.py runserver
```

Acesse → **http://127.0.0.1:8000**

---

## Rotas

| Método | URL                  | Descrição                              |
|--------|----------------------|----------------------------------------|
| GET    | `/`                  | Interface HTML (upload + histórico)    |
| POST   | `/detect-circles/`   | API de detecção (multipart `image`)    |
| GET    | `/history/<pk>/`     | JSON de uma detecção salva             |
| ANY    | `/admin/`            | Django Admin                           |

---

## Resposta da API

```json
{
  "image":         "<JPEG anotado em base64>",
  "circles_found": 5,
  "message":       "5 círculos detectados com sucesso."
}
```

---

## Como funciona

1. Imagem recebida via `request.FILES['image']`
2. `services.detect_circles_in_image()` processa com OpenCV
3. `cv2.HoughCircles` com parâmetros adaptativos ao tamanho
4. Círculos coloridos e numerados desenhados na imagem
5. Resultado salvo no SQLite via `Detection.objects.create(...)`
6. JPEG anotado retornado como base64
