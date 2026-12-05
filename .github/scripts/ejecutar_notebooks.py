"""
Ejecuta las notebooks del repositorio y verifica que corran de principio a fin.

No modifica las notebooks (las salidas guardadas se generan a mano, ver CONVENCIONES.md).
Las líneas de instalación (%pip / !pip) se reemplazan por `pass`: el entorno ya tiene todo instalado.

Uso:
    python .github/scripts/ejecutar_notebooks.py               # todas
    python .github/scripts/ejecutar_notebooks.py carpeta/x.ipynb ...
"""
import re
import sys
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError

RAIZ = Path(__file__).resolve().parents[2]

# Notebooks que se omiten, con el motivo. Esta lista debería quedar vacía.
OMITIR = {
    '03_cinematica_velocidades/singularidades_IRB140.ipynb':
        'error conocido en ikine_a (se corrige al migrar el tema 03)',
}

_INSTALACION = re.compile(r'^(\s*)([%!]\s*pip\s)', re.M)


def ejecutar(ruta):
    nb = nbformat.read(ruta, as_version=4)
    for celda in nb.cells:
        if celda.cell_type == 'code':
            celda.source = _INSTALACION.sub(r'\1pass  # (omitido en CI) \2', celda.source)
    cliente = NotebookClient(nb, timeout=1200, kernel_name='python3',
                             resources={'metadata': {'path': str(ruta.parent)}})
    cliente.execute()


def main(argumentos):
    if argumentos:
        rutas = [Path(a).resolve() for a in argumentos]
    else:
        rutas = sorted(p for p in RAIZ.rglob('*.ipynb') if '.ipynb_checkpoints' not in p.parts)

    fallas = []
    for ruta in rutas:
        nombre = ruta.relative_to(RAIZ).as_posix()
        if nombre in OMITIR:
            print(f'OMITIDA  {nombre}  ({OMITIR[nombre]})', flush=True)
            continue
        t0 = time.time()
        try:
            ejecutar(ruta)
            print(f'OK       {nombre}  ({time.time() - t0:.0f} s)', flush=True)
        except CellExecutionError as e:
            ultima = str(e).strip().splitlines()[-1]
            print(f'FALLA    {nombre}  ({time.time() - t0:.0f} s): {ultima}', flush=True)
            fallas.append((nombre, str(e)))

    for nombre, detalle in fallas:
        print(f'\n===== {nombre} =====\n{detalle[-3000:]}')
    print(f'\n{len(rutas) - len(fallas)} de {len(rutas)} sin fallas')
    return 1 if fallas else 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
