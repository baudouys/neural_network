import numpy as np

'''
En Deep Learning, on ne manipule pas des nombres isolés, mais des tenseurs (tableaux à n dimensions). 
NumPy permet d'effectuer des produits matriciels ultra-rapides.
Le produit scalaire : C'est le cœur du calcul. Pour chaque couche, on fait X.W + b.
Le Broadcasting : La capacité de NumPy à additionner un vecteur (biais) à chaque ligne d'une matrice automatiquement.

Ce script utilise uniquement NumPy et définit un réseau avec une couche d'entrée (2 neurones), une couche cachée (3 neurones) et une couche de sortie (1 neurone).
'''

# 1. Fonctions d'activation
def sigmoid(x):
    '''transforme n'importe quelle valeur en un nombre entre 0 et 1'''
    return 1 / (1 + np.exp(-x))

def sigmoid_derivative(x):
    '''Indispensable pour la rétropropagation afin de savoir comment ajuster les poids'''
    return x * (1 - x)

# 2. Données d'entraînement (Problème XOR)
# Entrées : [A, B] | Sorties : A XOR B
X = np.array([[0,0], [0,1], [1,0], [1,1]])
y = np.array([[0], [1], [1], [0]])

# 3. Initialisation des poids et biais (aléatoire)
np.random.seed(42)
input_neurons = 2
hidden_neurons = 3
output_neurons = 1

# Poids entre entrée et couche cachée
W1 = np.random.uniform(size=(input_neurons, hidden_neurons))
# Poids entre couche cachée et sortie
W2 = np.random.uniform(size=(hidden_neurons, output_neurons))

learning_rate = 0.5

# 4. Boucle d'entraînement
for epoch in range(10000):
    # --- FORWARD PROPAGATION ---
    hidden_layer_input = np.dot(X, W1)
    hidden_layer_output = sigmoid(hidden_layer_input)
    
    output_layer_input = np.dot(hidden_layer_output, W2)
    predicted_output = sigmoid(output_layer_input)

    # --- BACKPROPAGATION ---
    # Calcul de l'erreur à la sortie
    error = y - predicted_output
    d_predicted_output = error * sigmoid_derivative(predicted_output)

    # Calcul de l'erreur de la couche cachée
    error_hidden_layer = d_predicted_output.dot(W2.T)
    d_hidden_layer = error_hidden_layer * sigmoid_derivative(hidden_layer_output)

    # Mise à jour des poids
    W2 += hidden_layer_output.T.dot(d_predicted_output) * learning_rate
    W1 += X.T.dot(d_hidden_layer) * learning_rate

# 5. Test du modèle
print("Prédictions après 10 000 itérations :")
print(predicted_output)

""" 
Résultats d'exécution
Prédictions après 10 000 itérations :
[[0.04656044]
 [0.9712886 ]
 [0.97128643]
 [0.01123776]] 
 Ces résultats de rapprochent bien de 0 1 1 0, montrant que le modèle apprend bien
 """
