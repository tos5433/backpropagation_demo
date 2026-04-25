"""
============================================================
Seminararbeit: Backpropagation - Mechanik des Lernens
Begleitcode zu Kapitel 4
============================================================
"""

# ============================================================
# IMPORTS
# ============================================================

import os
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons


# ============================================================
# REPRODUZIERBARKEIT
# ============================================================

torch.manual_seed(42)
np.random.seed(42)


# ============================================================
# PLOT-ORDNER ANLEGEN
# ============================================================

os.makedirs("plots", exist_ok=True)


# ============================================================
# 4.1 DATENSATZ UND PROBLEMSTELLUNG
# ============================================================

X, y = make_moons(n_samples=500, noise=0.2, random_state=42)

X_tensor = torch.tensor(X, dtype=torch.float32)
y_tensor = torch.tensor(y, dtype=torch.float32).unsqueeze(1)


# ============================================================
# 4.2 AUFBAU DES NETZES
# ============================================================

class SimpleMLP(nn.Module):
    def __init__(self):
        super().__init__()

        self.fc1 = nn.Linear(2, 16)
        self.fc2 = nn.Linear(16, 8)
        self.fc3 = nn.Linear(8, 1)

        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.fc1(x)
        x = self.relu(x)

        x = self.fc2(x)
        x = self.relu(x)

        x = self.fc3(x)

        return x


model = SimpleMLP()
loss_function = nn.BCEWithLogitsLoss()
optimizer = optim.Adam(model.parameters(), lr=0.1)


# Gewichte vor dem Training speichern
weights_before = {name: param.clone().detach()
                  for name, param in model.named_parameters()}


# ============================================================
# HILFSFUNKTION: ENTSCHEIDUNGSGRENZE BERECHNEN
# ============================================================

def get_decision_boundary_data(model, X):
    x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
    y_min, y_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5

    xx, yy = np.meshgrid(
        np.linspace(x_min, x_max, 200),
        np.linspace(y_min, y_max, 200)
    )

    grid = torch.tensor(
        np.c_[xx.ravel(), yy.ravel()],
        dtype=torch.float32
    )

    with torch.no_grad():
        logits = model(grid)
        probabilities = torch.sigmoid(logits).numpy()

    Z = probabilities.reshape(xx.shape)
    return xx, yy, Z


xx_before, yy_before, Z_before = get_decision_boundary_data(model, X)


# ============================================================
# 4.3 TRAININGSPROZESS
# ============================================================

n_epochs = 2000
losses = []

for epoch in range(1, n_epochs + 1):

    predictions = model(X_tensor)
    loss = loss_function(predictions, y_tensor)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    losses.append(loss.item())

    if epoch == 1 or epoch % 50 == 0:
        print(f"Epoche {epoch:4d}/{n_epochs} | Loss: {loss.item():.4f}")


xx_after, yy_after, Z_after = get_decision_boundary_data(model, X)


# ============================================================
# 4.4 MINI-BACKPROP
# ============================================================

x = torch.tensor(3.0, requires_grad=True)
y_mini = x ** 2
y_mini.backward()

manual_gradient = 2 * x.item()

text_mini_backprop = (
    "4.4  MINI-BACKPROP: AUTOGRAD vs. MANUELLE BERECHNUNG\n"
    "────────────────────────────────────────────────────\n"
    f"Funktion:          y = x²\n"
    f"x-Wert:            {x.item()}\n"
    f"Manuell (2x):      dy/dx = {manual_gradient}\n"
    f"Autograd (.grad):  dy/dx = {x.grad.item()}\n"
    "\n"
    "→ PyTorch berechnet exakt den gleichen Gradienten wie\n"
    "   die manuelle Ableitung nach der Kettenregel."
)

print("\n" + text_mini_backprop)


# ============================================================
# 4.5 GRADIENTEN-ANALYSE
# ============================================================

predictions = model(X_tensor)
loss = loss_function(predictions, y_tensor)

optimizer.zero_grad()
loss.backward()

lines_grad = ["4.5  GRADIENTEN-ANALYSE (ein Trainingsschritt)",
              "────────────────────────────────────────────────"]

for name, param in model.named_parameters():
    lines_grad.append(
        f"{name:<11} │ Shape {str(tuple(param.shape)):<9} "
        f"│ Grad {str(tuple(param.grad.shape)):<9} "
        f"│ Wert {param.grad.flatten()[0].item():+.4f}"
    )

lines_grad.append("")
lines_grad.append("→ Parameter- und Gradient-Shapes stimmen überein.")
lines_grad.append("   Bestätigt die Herleitung aus Kapitel 3.")

text_gradients = "\n".join(lines_grad)
print("\n" + text_gradients)


# ============================================================
# GEWICHTSVERÄNDERUNG
# ============================================================

lines_weights = ["GEWICHTSVERÄNDERUNG durch das Training",
                 "────────────────────────────────────────"]

for name, param in model.named_parameters():
    before = weights_before[name]
    after = param.detach()

    diff_mean = (after - before).abs().mean().item()
    diff_max = (after - before).abs().max().item()

    lines_weights.append(
        f"{name:<11} │ Ø-Änderung {diff_mean:+.4f} "
        f"│ Max {diff_max:+.4f}"
    )

lines_weights.append("")
lines_weights.append("→ Die Gewichte haben sich deutlich von der")
lines_weights.append("   Zufallsinitialisierung entfernt.")
lines_weights.append("   Diese Änderung IST das, was das Netz gelernt hat.")

text_weights = "\n".join(lines_weights)
print("\n" + text_weights)


# ============================================================
# HILFSFUNKTION: TEXT-PANEL ALS BILD SPEICHERN
# ============================================================

def save_text_panel(text, filename, width_inches=10, height_inches=5,
                    fontsize=11):
    """
    Speichert einen Text als sauberes PNG-Bild fuer die Praesentation.
    """
    fig, ax = plt.subplots(figsize=(width_inches, height_inches))
    ax.axis("off")

    # Heller Hintergrund mit Rahmen
    ax.add_patch(plt.Rectangle((0, 0), 1, 1,
                                transform=ax.transAxes,
                                facecolor="#fafafa",
                                edgecolor="#999999",
                                linewidth=1.2))

    ax.text(0.04, 0.95, text,
            transform=ax.transAxes,
            fontsize=fontsize,
            family="monospace",
            verticalalignment="top",
            horizontalalignment="left")

    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches="tight",
                facecolor="white")
    plt.close(fig)


# ============================================================
# EINZELBILDER SPEICHERN (für Präsentation)
# ============================================================

print("\nSpeichere Einzelbilder in 'plots/' ...")


# Bild 1: Rohdaten
fig1, ax1 = plt.subplots(figsize=(8, 6))
ax1.scatter(X[:, 0], X[:, 1], c=y, cmap="coolwarm", edgecolor="k", s=40)
ax1.set_title("make_moons: Zwei nichtlinear trennbare Klassen", fontsize=14)
ax1.set_xlabel("x₁", fontsize=12)
ax1.set_ylabel("x₂", fontsize=12)
plt.tight_layout()
plt.savefig("plots/1_rohdaten.png", dpi=300, bbox_inches="tight")
plt.close(fig1)


# Bild 2: Vor Training
fig2, ax2 = plt.subplots(figsize=(8, 6))
ax2.contourf(xx_before, yy_before, Z_before,
             levels=50, cmap="coolwarm", alpha=0.6)
ax2.scatter(X[:, 0], X[:, 1], c=y, cmap="coolwarm", edgecolor="k", s=40)
ax2.set_title("Entscheidungsgrenze VOR dem Training", fontsize=14)
ax2.set_xlabel("x₁", fontsize=12)
ax2.set_ylabel("x₂", fontsize=12)
plt.tight_layout()
plt.savefig("plots/2_vor_training.png", dpi=300, bbox_inches="tight")
plt.close(fig2)


# Bild 3: Loss
fig3, ax3 = plt.subplots(figsize=(8, 6))
ax3.plot(range(1, n_epochs + 1), losses, linewidth=1.5)
ax3.set_title("Loss-Verlauf während des Trainings", fontsize=14)
ax3.set_xlabel("Epoche", fontsize=12)
ax3.set_ylabel("Loss", fontsize=12)
ax3.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("plots/3_loss_verlauf.png", dpi=300, bbox_inches="tight")
plt.close(fig3)


# Bild 4: Nach Training
fig4, ax4 = plt.subplots(figsize=(8, 6))
ax4.contourf(xx_after, yy_after, Z_after,
             levels=50, cmap="coolwarm", alpha=0.6)
ax4.scatter(X[:, 0], X[:, 1], c=y, cmap="coolwarm", edgecolor="k", s=40)
ax4.set_title("Entscheidungsgrenze NACH dem Training", fontsize=14)
ax4.set_xlabel("x₁", fontsize=12)
ax4.set_ylabel("x₂", fontsize=12)
plt.tight_layout()
plt.savefig("plots/4_nach_training.png", dpi=300, bbox_inches="tight")
plt.close(fig4)


# Bild 5: Vergleich Vor/Nach
fig5, (ax5a, ax5b) = plt.subplots(1, 2, figsize=(14, 6))

ax5a.contourf(xx_before, yy_before, Z_before,
              levels=50, cmap="coolwarm", alpha=0.6)
ax5a.scatter(X[:, 0], X[:, 1], c=y, cmap="coolwarm", edgecolor="k", s=40)
ax5a.set_title("Vor dem Training", fontsize=14)
ax5a.set_xlabel("x₁", fontsize=12)
ax5a.set_ylabel("x₂", fontsize=12)

ax5b.contourf(xx_after, yy_after, Z_after,
              levels=50, cmap="coolwarm", alpha=0.6)
ax5b.scatter(X[:, 0], X[:, 1], c=y, cmap="coolwarm", edgecolor="k", s=40)
ax5b.set_title("Nach dem Training", fontsize=14)
ax5b.set_xlabel("x₁", fontsize=12)
ax5b.set_ylabel("x₂", fontsize=12)

plt.tight_layout()
plt.savefig("plots/5_vergleich_vor_nach.png", dpi=300, bbox_inches="tight")
plt.close(fig5)


# Bild 6: Mini-Backprop als Text-Panel
save_text_panel(text_mini_backprop, "plots/6_mini_backprop.png",
                width_inches=10, height_inches=4, fontsize=12)


# Bild 7: Gradienten-Analyse als Text-Panel
save_text_panel(text_gradients, "plots/7_gradienten.png",
                width_inches=11, height_inches=5, fontsize=11)


# Bild 8: Gewichtsveraenderung als Text-Panel
save_text_panel(text_weights, "plots/8_gewichtsaenderung.png",
                width_inches=11, height_inches=5, fontsize=11)


print("  Fertig. 8 Bilder gespeichert.")


# ============================================================
# SAMMEL-ÜBERSICHT (Vollbild beim Oeffnen)
# ============================================================

fig = plt.figure(figsize=(16, 14))

gs = fig.add_gridspec(
    nrows=4, ncols=2,
    height_ratios=[1.0, 1.0, 0.6, 0.9],
    hspace=0.45,
    wspace=0.20,
    left=0.06, right=0.97,
    top=0.93, bottom=0.04
)


# Plot 1: Rohdaten
ax = fig.add_subplot(gs[0, 0])
ax.scatter(X[:, 0], X[:, 1], c=y, cmap="coolwarm", edgecolor="k", s=30)
ax.set_title("1. Rohdaten: make_moons", fontsize=12)
ax.set_xlabel("x₁")
ax.set_ylabel("x₂")


# Plot 2: Vor Training
ax = fig.add_subplot(gs[0, 1])
ax.contourf(xx_before, yy_before, Z_before,
            levels=50, cmap="coolwarm", alpha=0.6)
ax.scatter(X[:, 0], X[:, 1], c=y, cmap="coolwarm", edgecolor="k", s=30)
ax.set_title("2. Vor dem Training", fontsize=12)
ax.set_xlabel("x₁")
ax.set_ylabel("x₂")


# Plot 3: Loss
ax = fig.add_subplot(gs[1, 0])
ax.plot(range(1, n_epochs + 1), losses, linewidth=1.5)
ax.set_title("3. Loss-Verlauf", fontsize=12)
ax.set_xlabel("Epoche")
ax.set_ylabel("Loss")
ax.grid(True, alpha=0.3)


# Plot 4: Nach Training
ax = fig.add_subplot(gs[1, 1])
ax.contourf(xx_after, yy_after, Z_after,
            levels=50, cmap="coolwarm", alpha=0.6)
ax.scatter(X[:, 0], X[:, 1], c=y, cmap="coolwarm", edgecolor="k", s=30)
ax.set_title("4. Nach dem Training", fontsize=12)
ax.set_xlabel("x₁")
ax.set_ylabel("x₂")


# Panel 5: Mini-Backprop (volle Breite)
ax = fig.add_subplot(gs[2, :])
ax.axis("off")
ax.add_patch(plt.Rectangle((0, 0), 1, 1,
                            transform=ax.transAxes,
                            facecolor="#f4f4f4",
                            edgecolor="#cccccc",
                            linewidth=0.8))
ax.text(0.02, 0.92, text_mini_backprop,
        transform=ax.transAxes,
        fontsize=10, family="monospace",
        verticalalignment="top")


# Panel 6: Gradienten
ax = fig.add_subplot(gs[3, 0])
ax.axis("off")
ax.add_patch(plt.Rectangle((0, 0), 1, 1,
                            transform=ax.transAxes,
                            facecolor="#f4f4f4",
                            edgecolor="#cccccc",
                            linewidth=0.8))
ax.text(0.02, 0.95, text_gradients,
        transform=ax.transAxes,
        fontsize=8.5, family="monospace",
        verticalalignment="top")


# Panel 7: Gewichts-Vergleich
ax = fig.add_subplot(gs[3, 1])
ax.axis("off")
ax.add_patch(plt.Rectangle((0, 0), 1, 1,
                            transform=ax.transAxes,
                            facecolor="#f4f4f4",
                            edgecolor="#cccccc",
                            linewidth=0.8))
ax.text(0.02, 0.95, text_weights,
        transform=ax.transAxes,
        fontsize=8.5, family="monospace",
        verticalalignment="top")


fig.suptitle(
    "Lernprozess eines Feedforward Neural Networks auf make_moons",
    fontsize=15, fontweight="bold", y=0.975
)


# ============================================================
# FENSTER MAXIMIEREN (funktioniert bei den meisten Backends)
# ============================================================
# Verschiedene Backends haben verschiedene Befehle - wir probieren
# der Reihe nach. try/except, damit das Skript nicht abstuerzt,
# falls keine der Methoden funktioniert.

try:
    manager = plt.get_current_fig_manager()

    # Windows (TkAgg) - haeufig in PyCharm
    try:
        manager.window.state("zoomed")
    except Exception:
        pass

    # Qt-Backend
    try:
        manager.window.showMaximized()
    except Exception:
        pass

    # WX-Backend
    try:
        manager.frame.Maximize(True)
    except Exception:
        pass

except Exception:
    pass

plt.show()

print("\nProgramm abgeschlossen.")