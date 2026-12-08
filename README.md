# Projecte 4 (Grup 11) - Implementació en Python

## Estructura dels fitxers
- `data_prep.py`: Càrrega, neteja i agregació dels CSVs de la carpeta `/data` (`DataCoSupplyChainDataset.csv` i `tokenized_access_logs.csv`) per construir els paràmetres $b_{i,r,m}$, $p_{i,r,m}$, $D_{i,r}$, $C_{r,m}$ i calibrar $\lambda_0$.
- `model_math.py`: Definició de la funció objectiu, el gradient, la diagonal de la matriu Hessiana, el risc mitjà de retard i la verificació numèrica de les condicions KKT.
- `optimizers.py`: Implementació del Descens de Gradient Projectat, Mètode de Newton Projectat (amb projecció alternada de Dykstra sobre les restriccions lineals) i resolució de referència amb SLSQP (`scipy.optimize`).
- `experiments.py`: Execució completa dels experiments, comparació d'algorismes, verificació KKT, anàlisi de sensibilitat sobre $\lambda$ i generació de gràfiques a `/results`.

## Com executar-ho
1. Assegura't de tenir els fitxers CSV dins la carpeta `data/` al mateix nivell que els scripts:
   - `data/DataCoSupplyChainDataset.csv`
   - `data/tokenized_access_logs.csv`
2. Instal·la les dependències necessàries:
   ```bash
   pip install numpy pandas scipy matplotlib
   ```
3. Executa l'script principal d'experiments:
   ```bash
   python experiments.py
   ```
