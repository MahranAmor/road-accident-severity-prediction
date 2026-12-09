# 🚗 Prédiction de la Gravité des Accidents de la Route

Projet de Machine Learning pour prédire la gravité des accidents de la route en France (données 2022).

## 🌍 At a glance (English)

Predicts whether a road accident in France is **severe** (someone killed or hospitalised) from what is known
at the scene: time, weather, light, road type, number and type of vehicles, people involved.
Data: the 2022 ONISR open data, **55,302 accidents**, of which **14 % are severe**.

| | Plain XGBoost | Recall-tuned XGBoost (kept) |
|---|---|---|
| Accuracy | **0.894** | 0.828 |
| Recall (severe) | 0.453 | **0.816** |
| Precision (severe) | 0.690 | 0.440 |
| F1 (severe) | 0.547 | **0.571** |
| ROC-AUC | – | 0.893 |

*Held-out test set of 11,061 accidents (80/20 split), 8 features chosen with SelectKBest,
from `notebooks/final Model.executed.ipynb`.*

**Why the second model, even with lower accuracy:** with 14 % severe cases, a model can look 89 % accurate
while missing more than half of the severe accidents. Here missing a severe accident costs more than a
false alarm, so the model was tuned for recall (`scale_pos_weight` by 5-fold cross-validation), and its
decision threshold (0.67) was picked on out-of-fold training predictions with the F2 score, never on the test set.

**Stack:** pandas, scikit-learn, XGBoost, FastAPI backend, HTML/JS frontend, pytest.

## 📁 Structure du Projet

```
road-accident-severity-prediction/
├── backend/                        # Backend API (FastAPI)
│   ├── app/                       # Application principale
│   │   ├── main.py               # Point d'entrée de l'API
│   │   └── api.py                # Routes API
│   ├── core/                      # Configuration et utilitaires core
│   │   ├── config.py             # Configuration de l'application
│   │   └── logger.py             # Configuration du logging
│   ├── models/                    # Modèles de données (Pydantic)
│   │   └── schemas.py            # Schémas de requêtes/réponses
│   ├── services/                  # Logique métier
│   │   └── model_service.py     # Service de prédiction ML
│   └── utils/                     # Utilitaires
│       └── data_utils.py         # Utilitaires pour les données
├── frontend/                       # Interface utilisateur
│   ├── src/                       # Code source frontend
│   │   ├── index.html            # Page principale
│   │   ├── app.js                # Logique JavaScript
│   │   └── styles.css            # Styles CSS
│   └── public/                    # Assets statiques
├── data/                          # Données brutes et traitées
│   ├── carcteristiques-2022.csv  # Caractéristiques des accidents
│   ├── usagers-2022 (1).csv      # Informations sur les usagers
│   ├── vehicules-2022.csv        # Informations sur les véhicules
│   ├── lieux-2022.csv            # Informations sur les lieux
│   └── dataset_final_processed.csv # Dataset final pour le modèle
├── models/                        # Modèles ML entraînés (.joblib)
├── notebooks/                     # Jupyter notebooks (exploration/training)
│   ├── Analyze_accident.ipynb
│   ├── Modelisation.ipynb
│   └── final Model.executed.ipynb
├── tests/                         # Tests automatisés
│   ├── unit/                     # Tests unitaires
│   │   └── test_model_service.py
│   ├── integration/              # Tests d'intégration
│   │   └── test_api.py
│   ├── conftest.py               # Configuration pytest
│   └── __init__.py
├── scripts/                       # Scripts utilitaires
│   └── save_model.py             # Sauvegarde du modèle
├── .env.example                   # Template de configuration
├── .flake8                        # Configuration Flake8
├── .gitignore                     # Exclusions Git
├── requirements.txt               # Dépendances production
├── requirements-dev.txt           # Dépendances développement
├── setup.cfg                      # Configuration outils Python
└── README.md                      # Documentation
```

## 🎯 Objectif

Prédire la gravité d'un accident (grave/non grave) en fonction de :
- Caractéristiques de l'accident (jour, heure, météo, luminosité)
- Informations sur les usagers (âge, nombre, présence de piétons)
- Informations sur les véhicules (nombre, type)
- Informations sur le lieu (type de route, conditions)

## 🔧 Installation

1. **Cloner le repository**
```bash
git clone https://github.com/MahranAmor/road-accident-severity-prediction.git
cd road-accident-severity-prediction
```

2. **Créer un environnement virtuel**
```bash
python -m venv .venv
.venv\Scripts\activate  # Windows
source .venv/bin/activate  # Linux/Mac
```

3. **Installer les dépendances**
```bash
# Production
pip install -r requirements.txt

# Développement (inclut les outils de test/qualité)
pip install -r requirements-dev.txt
```

4. **Configurer l'environnement (optionnel)**
```bash
# Copier le template
copy .env.example .env  # Windows
# cp .env.example .env  # Linux/Mac

# Éditer .env si nécessaire
```

## 🚀 Utilisation

### ⚡ Méthode Rapide (Recommandée)

**Étape 1 - Démarrer le Backend:**
```bash
# Double-cliquer sur ce fichier (Windows):
start-backend.bat

# Ou en ligne de commande:
python -m uvicorn backend.app.main:app --reload --host 127.0.0.1 --port 8000
```

✅ Attendez de voir: `Application startup complete`
✅ Testez: http://localhost:8000/health

**Étape 2 - Démarrer le Frontend:**
```bash
# Ouvrir un NOUVEAU terminal, puis double-cliquer:
start-frontend.bat

# Ou en ligne de commande:
cd frontend\src
python -m http.server 3000
```

✅ Le navigateur s'ouvrira automatiquement
✅ Page de test: http://localhost:3000/test-connection.html
✅ Application: http://localhost:3000/index.html

---

### 🔍 Diagnostic en cas de problème

```bash
# Double-cliquer sur:
test-system.bat
```

Cela vérifiera automatiquement:
- ✅ Si le backend fonctionne
- ✅ Si l'API répond
- ✅ Ouvrira une page de test

**Voir aussi:** [TROUBLESHOOTING.md](TROUBLESHOOTING.md) pour résoudre les problèmes

---

### 📚 Documentation API

Une fois le backend démarré:
- Documentation interactive: http://localhost:8000/api/docs
- ReDoc: http://localhost:8000/api/redoc
- Health check: http://localhost:8000/health

### Explorer les données

Ouvrir les notebooks dans `notebooks/` avec Jupyter:
```bash
jupyter notebook notebooks/
```

### Tests

```bash
# Exécuter tous les tests
pytest

# Tests avec coverage
pytest --cov=backend --cov-report=html

# Tests spécifiques
pytest tests/unit/
pytest tests/integration/
```

### Qualité du code

```bash
# Formater le code
black backend/

# Vérifier le style
flake8 backend/

# Trier les imports
isort backend/
``` 

## 📊 Dataset Final

- **Lignes** : 55 302 accidents
- **Colonnes** : 30 features + la cible
- **Cible** : `grave` (0 = non grave, 1 = grave)

### Features principales
- `nb_usagers` : Nombre d'usagers impliqués
- `age_moyen` : Âge moyen des usagers
- `nb_vehicules` : Nombre de véhicules impliqués
- `presence_pieton` : Présence d'un piéton (0/1)
- `lum` : Luminosité
- `atm` : Conditions atmosphériques
- etc.

## 👥 Contributeurs

- Mahran Amor
- Ayoub Kallel

## 📝 Licence

Code sous licence MIT (voir `LICENSE`). Ce projet utilise des données publiques de l'ONISR (Observatoire National Interministériel de la Sécurité Routière).

## 🔗 Sources

- [Données accidents ONISR](https://www.data.gouv.fr/fr/datasets/bases-de-donnees-annuelles-des-accidents-corporels-de-la-circulation-routiere-annees-de-2005-a-2022/)
