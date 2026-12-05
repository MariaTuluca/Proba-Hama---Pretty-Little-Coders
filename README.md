# Proba Hama — Clasificarea Celulelor Sanguine (BloodMNIST)
**Echipa:** Pretty Little Coders

Acest proiect implementează pipeline-ul complet pentru clasificarea celor 8 tipuri de celule sanguine din setul BloodMNIST, incluzând verificarea datelor, antrenarea stratificată în 5 fold-uri a trei arhitecturi complementare de rețele neuronale (convoluționale și Vision Transformer) și evaluarea prin Test-Time Augmentation (8x TTA).

1. **Preprocesare și Strategie de Antrenare**
   Scriptul începe prin validarea integrității imaginilor și a etichetelor (verificarea distribuției celor 8 clase, absența valorilor lipsă și alinierea exactă a ID-urilor de test). Pentru a preveni suprapotrivirea și a respecta invarianța la orientare a imaginilor microscopice, sunt aplicate redimensionarea bicubică, rotații exacte la 90 de grade, oglindiri orizontale și verticale, rotații fine de până la 15 grade, variații ușoare de culoare și normalizare ImageNet. Antrenarea folosește `StratifiedKFold` (5 fold-uri, seed 42) pentru a evita orice scurgere de informație între antrenare și validare, optimizatorul `AdamW`, scheduler `CosineAnnealingLR`, Label Smoothing (0.05), regularizare Dropout/DropPath și precizie mixtă (AMP) pe GPU.

2. **Modelele Implementate (Contribuția Claudiei)**
   * **ConvNeXt-Small (`convnext_small.fb_in22k_ft_in1k`):** Antrenat timp de 22 de epoci la rezoluția 128×128 și evaluat prin inferență Multi-Scale 8x TTA pe rezoluțiile 128×128 și 144×144. Acest model obține individual un scor de **0.98226** pe clasamentul public și salvează predicțiile out-of-fold și de test.
   * **EfficientNetV2-M (`tf_efficientnetv2_m.in21k_ft_in1k`):** Antrenat timp de 18 epoci la rezoluția 192×192 și evaluat cu 8x TTA, aducând diversitate arhitecturală prin blocurile *Fused-MBConv* și modulele de atenție pe canale (*Squeeze-and-Excitation*).

3. **Integrare în Ansamblul Echipei (3 Modele) și Rulare**
   Predicțiile probabilistice generate de aceste două rețele convoluționale sunt combinate prin medie geometrică ponderată în spațiul logaritmic cu arhitectura complementară bazată pe atenție globală dezvoltată în echipă (**Swin-Small**, Vision Transformer ierarhic), atingând un scor final de **0.98445** pe Public Leaderboard. Pentru rulare este necesar un GPU compatibil CUDA și bibliotecile PyTorch, `torchvision`, `timm`, NumPy, Pandas, `scikit-learn`, Pillow și Matplotlib, iar celulele se execută secvențial de sus în jos.
