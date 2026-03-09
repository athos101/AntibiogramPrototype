import json

from django.http import JsonResponse
from django.views import View
from django.views.generic import TemplateView
from django.utils.decorators import method_decorator
from django.views.decorators.csrf import csrf_exempt

from .models import Detection
from .services import preprocess_image, run_hough_on_preprocessed

ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'bmp', 'webp', 'tiff'}


class IndexView(TemplateView):
    """Página principal — formulário de upload + histórico."""
    template_name = 'detector/index.html'

    def get_context_data(self, **kwargs):
        context = super().get_context_data(**kwargs)
        context['history'] = Detection.objects.all()[:10]
        return context


@method_decorator(csrf_exempt, name='dispatch')
class PreprocessView(View):
    """
    POST /preprocess/
    Etapa 1: recebe a imagem, aplica resize + cinza + blur,
    devolve ao front a imagem pré-processada E a original
    redimensionada (para ser reenviada na etapa 2).

    Retorno:
        {
            'preprocessed_img': <b64>,   ← exibida no front (etapa 1)
            'original_resized': <b64>,   ← guardada no front para etapa 2
        }
    """

    def post(self, request, *args, **kwargs):
        if 'image' not in request.FILES:
            return JsonResponse({'error': 'Nenhum arquivo de imagem enviado.'}, status=400)

        uploaded = request.FILES['image']

        if uploaded.size == 0:
            return JsonResponse({'error': 'Arquivo vazio.'}, status=400)

        ext = uploaded.name.rsplit('.', 1)[-1].lower() if '.' in uploaded.name else ''
        if ext not in ALLOWED_EXTENSIONS:
            return JsonResponse(
                {'error': f'Formato não suportado. Use: {", ".join(sorted(ALLOWED_EXTENSIONS))}'},
                status=400,
            )

        try:
            result = preprocess_image(uploaded.read())
        except ValueError as exc:
            return JsonResponse({'error': str(exc)}, status=400)
        except Exception as exc:
            return JsonResponse({'error': f'Erro no pré-processamento: {exc}'}, status=500)

        return JsonResponse(result, status=200)

    def http_method_not_allowed(self, request, *args, **kwargs):
        return JsonResponse({'error': 'Método não permitido.'}, status=405)


@method_decorator(csrf_exempt, name='dispatch')
class DetectCirclesView(View):
    """
    POST /detect-circles/
    Etapa 2: recebe via JSON os base64 da imagem pré-processada
    e da original redimensionada (ambos gerados na etapa 1),
    roda HoughCircles e devolve o resultado final.

    Body JSON:
        {
            'preprocessed_img': <b64>,
            'original_resized': <b64>,
            'filename':         <str>,   ← opcional, para salvar no banco
        }

    Retorno compatível com o cliente Flutter:
        {
            'image':         <b64>,
            'circles_found': <int>,
            'message':       <str>,
        }
    """

    def post(self, request, *args, **kwargs):
        try:
            body = json.loads(request.body)
        except (json.JSONDecodeError, ValueError):
            return JsonResponse({'error': 'Body deve ser JSON válido.'}, status=400)

        preprocessed_b64 = body.get('preprocessed_img', '')
        original_b64     = body.get('original_resized', '')
        filename         = body.get('filename', 'imagem')

        if not preprocessed_b64 or not original_b64:
            return JsonResponse(
                {'error': 'Campos "preprocessed_img" e "original_resized" são obrigatórios.'},
                status=400,
            )

        try:
            result = run_hough_on_preprocessed(preprocessed_b64, original_b64)
        except ValueError as exc:
            return JsonResponse({'error': str(exc)}, status=400)
        except Exception as exc:
            return JsonResponse({'error': f'Erro na detecção: {exc}'}, status=500)

        # Persiste as duas imagens no SQLite
        Detection.objects.create(
            filename         = filename,
            circles          = result['circles_found'],
            message          = result['message'],
            preprocessed_img = preprocessed_b64,
            result_img       = result['image'],
        )

        return JsonResponse(result, status=200)

    def http_method_not_allowed(self, request, *args, **kwargs):
        return JsonResponse({'error': 'Método não permitido.'}, status=405)


class DetectionDetailView(View):
    """GET /history/<pk>/ — retorna JSON completo de uma detecção salva."""

    def get(self, request, pk, *args, **kwargs):
        try:
            d = Detection.objects.get(pk=pk)
        except Detection.DoesNotExist:
            return JsonResponse({'error': 'Detecção não encontrada.'}, status=404)

        return JsonResponse({
            'id':              d.pk,
            'filename':        d.filename,
            'circles':         d.circles,
            'message':         d.message,
            'preprocessed_img': d.preprocessed_img,
            'image':           d.result_img,
            'created_at':      d.created_at.strftime('%d/%m/%Y %H:%M:%S'),
        })
