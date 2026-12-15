import os
from torchvision import datasets, transforms


def _squeeze_target(y):
    """Converte le etichette (1,) di MedMNIST in interi scalari per CrossEntropyLoss."""
    return int(y.squeeze())


def _make_transforms(train_augmentations):
    base = [transforms.ToTensor()]
    train_tf = transforms.Compose(train_augmentations + base)
    eval_tf = transforms.Compose(base)
    return train_tf, eval_tf


def load_cifar10(data_dir):
    train_tf, eval_tf = _make_transforms(
        train_augmentations=[
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
        ],
    )
    train_aug = datasets.CIFAR10(data_dir, train=True, download=True, transform=train_tf)
    train_eval = datasets.CIFAR10(data_dir, train=True, download=True, transform=eval_tf)
    test_set = datasets.CIFAR10(data_dir, train=False, download=True, transform=eval_tf)
    meta = {"in_channels": 3, "num_classes": 10, "num_train": len(train_aug)}
    return train_aug, train_eval, test_set, meta


def load_cifar100(data_dir):
    train_tf, eval_tf = _make_transforms(
        train_augmentations=[
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
        ],
    )
    train_aug = datasets.CIFAR100(data_dir, train=True, download=True, transform=train_tf)
    train_eval = datasets.CIFAR100(data_dir, train=True, download=True, transform=eval_tf)
    test_set = datasets.CIFAR100(data_dir, train=False, download=True, transform=eval_tf)
    meta = {"in_channels": 3, "num_classes": 100, "num_train": len(train_aug)}
    return train_aug, train_eval, test_set, meta


def load_svhn(data_dir):
    train_tf, eval_tf = _make_transforms(
        train_augmentations=[transforms.RandomCrop(32, padding=2)],
    )
    train_aug = datasets.SVHN(data_dir, split="train", download=True, transform=train_tf)
    train_eval = datasets.SVHN(data_dir, split="train", download=True, transform=eval_tf)
    test_set = datasets.SVHN(data_dir, split="test", download=True, transform=eval_tf)
    meta = {"in_channels": 3, "num_classes": 10, "num_train": len(train_aug)}
    return train_aug, train_eval, test_set, meta


def load_medmnist(name, data_dir):
    try:
        import medmnist
        from medmnist import INFO
    except ImportError as e:
        raise ImportError(
            "Per usare MedMNIST installa il pacchetto: pip install medmnist"
        ) from e

    os.makedirs(data_dir, exist_ok=True)
    info = INFO[name]
    in_channels = info["n_channels"]
    num_classes = len(info["label"])

    train_tf, eval_tf = _make_transforms(
        train_augmentations=[
            transforms.RandomCrop(28, padding=2),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
        ],
    )

    DataClass = getattr(medmnist, info["python_class"])
    train_aug = DataClass(
        root=data_dir,
        split="train",
        download=True,
        transform=train_tf,
        target_transform=_squeeze_target,
    )
    train_eval = DataClass(
        root=data_dir,
        split="train",
        download=True,
        transform=eval_tf,
        target_transform=_squeeze_target,
    )
    test_set = DataClass(
        root=data_dir,
        split="test",
        download=True,
        transform=eval_tf,
        target_transform=_squeeze_target,
    )
    meta = {"in_channels": in_channels, "num_classes": num_classes, "num_train": len(train_aug)}
    return train_aug, train_eval, test_set, meta


LOADERS = {
    "cifar10": load_cifar10,
    "cifar100": load_cifar100,
    "svhn": load_svhn,
    "bloodmnist": lambda d: load_medmnist("bloodmnist", d),
    "pathmnist": lambda d: load_medmnist("pathmnist", d),
}


def get_dataset(name, data_dir="./data"):
    name = name.lower()
    if name not in LOADERS:
        raise ValueError(f"Dataset '{name}' non supportato. Scelte valide: {list(LOADERS)}")
    return LOADERS[name](data_dir)

"""
SPIEGAZIONE DEL CODICE:
Questo modulo fornisce funzioni per caricare diversi dataset di immagini, 
tra i quali CIFAR-10, CIFAR-100, SVHN e MedMNIST

La scelta del dataset avviene tramite la funzione get_dataset 
ricevuti in ingresso il nome del dataset (e la directory dei dati per MedMNIST)
invoca la funzione corrispondente.

Quando viene invocata una funzione vengono restituiti 4 oggetti:
- train_aug: il dataset di addestramento con le trasformazioni di data augmentation applicate
- train_eval: il dataset di addestramento senza le trasformazioni di data augmentation (solo normalizzazione)
- test_set: il dataset di test senza le trasformazioni di data augmentation (solo normalizzazione)
- meta: un dizionario contenente informazioni sul dataset, 
  come il numero di canali di input, il numero di classi e il numero di campioni nel dataset di addestramento

train aug servono per l'addestramento del modello, mentre train eval per il processo di campionamento dei dati
meta serve per configurare la CNN in base al dataset scelto (numero di canali di input e numero di classi)

La funzione squeeze_target serve per convertire le etichette dei dataset MedMNIST da tensori di forma (1,) a interi scalari

make trasforms rappresenta la pipeline di trasformazioni da applicare ai dati,
per il training vengono applicate le trasformazioni di data augmentation
mentre per il test e il campionamento dei dati vengono applicate solo le trasformazioni di base (ToTensor e Normalizzazione) NO AUGMENTATION
"""