import json

from django.http import JsonResponse
from django.views import View
from django.views.generic import TemplateView
from django.utils.decorators import method_decorator
from django.views.decorators.csrf import csrf_exempt

from .models import Detection
from .services import detect_circles_in_image

ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'bmp', 'webp', 'tiff'}


class IndexView(TemplateView):
    """Página principal — formulário de upload + histórico."""
    template_name = 'detector/index.html'

    def get_context_data(self, **kwargs):
        context = super().get_context_data(**kwargs)
        context['history'] = Detection.objects.all()[:10]
        return context


@method_decorator(csrf_exempt, name='dispatch')
class DetectCirclesView(View):
    """
    POST /detect-circles/
    Recebe multipart/form-data com campo 'image'.
    Retorna JSON: { image, circles_found, message }
    """

    def post(self, request, *args, **kwargs):
        # ── validações ────────────────────────────────────────────────────────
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

        # ── detecção ─────────────────────────────────────────────────────────
        try:
            image_bytes = uploaded.read()
            result = detect_circles_in_image(image_bytes)
        except ValueError as exc:
            return JsonResponse({'error': str(exc)}, status=400)
        except Exception as exc:
            return JsonResponse({'error': f'Erro ao processar imagem: {exc}'}, status=500)

        # ── persiste no SQLite via ORM ────────────────────────────────────────
        Detection.objects.create(
            filename   = uploaded.name,
            circles    = result['circles_found'],
            message    = result['message'],
            result_img = result['image'],
        )

        return JsonResponse(result, status=200)

    def http_method_not_allowed(self, request, *args, **kwargs):
        return JsonResponse({'error': 'Método não permitido.'}, status=405)


class DetectionDetailView(View):
    """GET /history/<pk>/ — retorna JSON de uma detecção salva."""

    def get(self, request, pk, *args, **kwargs):
        try:
            detection = Detection.objects.get(pk=pk)
        except Detection.DoesNotExist:
            return JsonResponse({'error': 'Detecção não encontrada.'}, status=404)

        return JsonResponse({
            'id':          detection.pk,
            'filename':    detection.filename,
            'circles':     detection.circles,
            'message':     detection.message,
            'image':       detection.result_img,
            'created_at':  detection.created_at.strftime('%d/%m/%Y %H:%M:%S'),
        })
