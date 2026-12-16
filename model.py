import torch
from torch import nn


class CustomCNN(nn.Module):
    def __init__(self, in_channels, num_classes, emb_dim = 256, dropout_p = 0.3, conv_dropout_p = 0.1):
        super().__init__()
        self.features = nn.Sequential(
            # Blocco 1: 32x32 -> 16x16
            nn.Conv2d(in_channels, 64, kernel_size=3, padding=1), #64 filtri indipendenti, che equivalgono a 3 matrici (se RGB) 3x3 impilate, scorrono l'immagine e ogni uno di loro produce una feature map
            #feature map => matrice che rappresenta il risultato prodotto da un filtro dopo aver analizzato l'immagine, ogni filtro analizza informazioni diverse
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Dropout2d(conv_dropout_p),

            # Blocco 2: 16x16 -> 8x8
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Dropout2d(conv_dropout_p),

            # Blocco 3: 8x8 -> 4x4
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Dropout2d(conv_dropout_p),

            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
        )

        # Strato di embedding (pronto per calcolare le distanze l2 di Core-Set)
        self.embedding = nn.Sequential(
            nn.Linear(256, emb_dim),
            nn.ReLU(inplace=True),
        )
        self.dropout = nn.Dropout(p=dropout_p) #effettivamente serve a qualcosa il dropout? sulla lineare fa poco e nulla
        #dovrebbe essere necessario in una delle strategie da implementare
        self.classifier = nn.Linear(emb_dim, num_classes)

    def forward(self, x, return_embedding: bool = False):
        h = self.features(x)
        emb = self.embedding(h)
        logits = self.classifier(self.dropout(emb))
        if return_embedding:
            return logits, emb
        return logits

"""
nn.Module è la classe base per tutti i modelli Pytorch
__init__ è il costruttore della classe, in cui vengono definiti alcuni parametri
- numero di canali in ingresso (in_channels) posto ad 1 per immagini in bianco e nero, a 3 per RGB
- numero di classi (num_classes) numero di classi di output del modello
- dimensione dell'embedding (emb_dim) dimensione dello spazio di embedding in cui vengono proiettati i dati prima della classificazione
  è la dimensione del vettore nel quale vengono compresse le informazioni dell'immagine prima di passare allo strato di classificazione
  valore troppo alto => rischio di overfitting e aumento dei tempi di addestramento
  valore troppo basso => rischio di perdita di informazioni e riduzione della capacità del modello di distinguere tra le classi
- probabilità di dropout (dropout_p) probabilità di spegnere un neurone durante l'addestramento

NN.Sequential concatena gli strati della rete l'output di uno diventa l'input del successivo
ogni blocco esegue questa sequnza di operazioni:
- convoluzione (nn.Conv2d) applica un determinato numero di filtri 3x3 all'immagine
  questi filtri scorrono sull'immagine e producono feature map
  l'insieme delle feature map rappresentano le caratteristiche dell'immagine apprese dal modello
  
  all'inizio abbiamo 64 filtri, ogni filtro corrispondono a 3 matrici 3x3 sovrapposti
  ogni filtro scorre lungo l'immagine e produce una feature map, alla fine del primo blocco abbiamo 64 feature map
  ogni feature map rappresenta una caratteristica diversa dell'immagine,
  nel primo blocco ogni feature map è una matrice 32x32, impilate insieme formano il tensore 64x32x32 che verrà analizzato alla prossima convoluzione
  alla seconda convoluzione abbiamo 64 filtri di dimensione 64x3x3, ancora vengono prodotte 64 feature map
  alla terza convoluzione 128 filtri 64x3x3 scorrono il tensore 64x16x16 e producono 128 feature map 128x16x16
  e così via
  all'ultimo blocco abbiamo 256 filtri 128x3x3 che producono 256 feature map 256x8x8

  infine con AdaptiveAvgPool2d si riduce la dimensione delle feature map facendone la media
  si passa da 256 fm 4x4 a 256 fm 1x1

  Attraverso la flatten, si trasforma il tensore 256x1x1 in un vettore di dimensione 256 
  contenente tutte le informazioni che il modello ha estratto dall'immagine

- normalizzazione (nn.BatchNorm2d) normalizza le feature map per migliorare la stabilità e la velocità di addestramento
  normalizza le feature in modo che abbiano media 0 e varianza 1
- funzione di attivazione (nn.ReLU) introduce non linearità al modello
- pooling (nn.MaxPool2d) riduce la dimensione spaziale delle feature map

Il metodo forward definisce il flusso dei dati attraverso la rete
- h = self.features(x) passa l'immagine attraverso i blocchi convoluzionali e ottiene un vettore di dimensione 256
- emb = self.embedding(h) proietta il vettore di dimensione 256 in uno spazio di embedding di dimensione emb_dim
- logits = self.classifier(self.dropout(emb)) passa il vettore di embedding attraverso uno strato lineare 
  per ottenere i logit di dimensione num_classes
- il dropout viene applicato per ridurre l'overfitting durante l'addestramento, spegnendo casualmente alcuni neuroni

Il metodo forward definisce come i dati passano attraverso la rete

circa 1,2 milioni di parametri (dipende lievente dal dataset da analizzare)

"""