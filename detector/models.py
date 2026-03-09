from django.db import models


class Detection(models.Model):
    filename         = models.CharField(max_length=255)
    circles          = models.IntegerField(default=0)
    message          = models.TextField()
    preprocessed_img = models.TextField()   # etapa 1 — cinza+blur em base64
    result_img       = models.TextField()   # etapa 2 — original + círculos em base64
    created_at       = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ['-created_at']
        verbose_name = 'Detecção'
        verbose_name_plural = 'Detecções'

    def __str__(self):
        return f"{self.filename} — {self.circles} círculo(s) [{self.created_at:%d/%m/%Y %H:%M}]"
