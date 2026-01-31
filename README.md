# YOLO Desktop UI (PyQt6)

Application desktop simple pour faire de la détection d’objets avec **YOLOv8 (Ultralytics)** via une interface **PyQt6** :
- Charger une image
- Lancer la détection (confidence réglable)
- Afficher les bounding boxes
- Exporter le résultat en `result.jpg`

---

## ✅ Prérequis
- Windows 10/11 (fonctionne aussi Linux/Mac, mais ce README est optimisé Windows)
- Python recommandé : **3.10 / 3.11 / 3.12**
- Connexion internet au 1er lancement (pour télécharger `yolov8n.pt`)

> ⚠️ Évite Python 3.14 pour PyTorch/Ultralytics sur Windows (risque de problèmes DLL).

---

