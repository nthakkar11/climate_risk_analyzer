from django.urls import path
from . import views

urlpatterns = [
    path('', views.home, name='home'),
    path('upload/', views.upload_portfolio, name='upload_portfolio'),
    path('results/<int:portfolio_id>/', views.results, name='results'),
    path('export-pdf/<int:portfolio_id>/', views.export_pdf, name='export_pdf'),
]
