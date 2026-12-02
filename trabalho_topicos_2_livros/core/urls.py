from django.urls import path

from .views import (
    dashboard,
    hub,
    questao1_vader,
    questao2_bag_of_words,
    questao3_tfidf,
    sentimento,
)

urlpatterns = [
    path('', hub, name='home'),
    path('graficos/', dashboard, name='graficos'),
    path('sentimento/', sentimento, name='sentimento'),
    path('questao/1-vader/', questao1_vader, name='questao1'),
    path('questao/2-bag-of-words/', questao2_bag_of_words, name='questao2'),
    path('questao/3-tfidf/', questao3_tfidf, name='questao3'),
]
