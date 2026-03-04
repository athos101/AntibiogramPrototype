from django.urls import path
from .views import IndexView, DetectCirclesView, DetectionDetailView

app_name = 'detector'

urlpatterns = [
    path('',                    IndexView.as_view(),          name='index'),
    path('detect-circles/',     DetectCirclesView.as_view(),  name='detect-circles'),
    path('history/<int:pk>/',   DetectionDetailView.as_view(), name='detection-detail'),
]
