Alex Guiu Azuara EAC6_Alex_Guiu_Azuara
- IAB_5073_EAC6_Guiu_A_Azuara
    - doc
        - exercises.ex1.html
        - exercises.ex2.html
        - exercises.ex3.html
        - exercises.ex4.html
        - exercises.ex5.html
        - exercises.ex6.html

Per a instal·lar el projecte en un entorn venv net, has de obrir un powershell, situarte a l'arrel del projecte, executar python -m venv venv, després .\venv\Scripts\Activate.ps1. Un cop apareguin les lletres (venv) al costat esquerra, executar python -m pip install -r requirements.txt, després situarte a la carpeta src i executar main.py
Per a executar el projecte, t'has de situar a la carpeta src i executar python main.py
Per a comprovar el pylint, situa't a l'arrel del projecte i executa: "python -m pylint src ". Veurás que comença a analitzar els diferents arxius
La documentació es genera amb la comanda python -m pydoc -w \exercises\ (nom arxiu), situat a la carpeta src
Per a executar el test, cal situarse a l'arrel del projecte, executar: " $env:PYTHONPATH = "src" " per a que pugui trobar l'arxiu, i seguidament: " python -m pytest tests\tests_ex4py -v "
Per últim, per a pujar aquest projecte a github, t'has de situar a l'arrel del projecte, fem les comandes:
    git init
    git add .
    Podem revisar els arxius que pujarem amb git status
    git commit -m "Pujem el projecte a github"
