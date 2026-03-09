from django.urls import path
from .views import IndexView, PreprocessView, DetectCirclesView, DetectionDetailView

app_name = 'detector'

urlpatterns = [
    path('',                   IndexView.as_view(),          name='index'),
    path('preprocess/',        PreprocessView.as_view(),     name='preprocess'),
    path('detect-circles/',    DetectCirclesView.as_view(),  name='detect-circles'),
    path('history/<int:pk>/',  DetectionDetailView.as_view(), name='detection-detail'),
]
