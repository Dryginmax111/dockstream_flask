import subprocess 
import re
import os
import shutil
import zipfile
import tarfile
from packaging import version as packaging_version
from packaging.markers import Marker
from packaging.requirements import Requirement
import importlib.metadata
import sys
from typing import List, Union, Dict, Tuple, Optional, Any
from datetime import datetime
import logging
 
class KickstartInstaller:
    def __init__(self, token_uzer: str, only_wheels=False):
        """Инициализация установщика SberOSC."""
        self.token_uzer = token_uzer
        self.temp_dir = None
        self._versions_cache: Dict[str, List[str]] = {}
        self._deps_cache: Dict[str, List[Dict[str, Any]]] = {}
        self._blacklist = set()
        self._resolved_in_session = set()
        self._installed_cache: Dict[str, str] = {}
        self.only_wheels = only_wheels
        
        # Данные для requirements
        self._blocked_names = set()      # Имена пакетов, реально встретивших 403
        self._final_remedies = []        # Только те, которые были заблокированы и вылечены
        self._final_roots = []           # Только те, которые были в исходном requirements.txt
        
        self.logger = None
        self._setup_logging()
        self._refresh_installed_cache_full()
        
    def _setup_logging(self):
        self.logger = None
        self.temp_dir = None
        # if not os.path.exists(self.temp_dir): os.makedirs(self.temp_dir)
        # ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        # lp = os.path.join(self.temp_dir, f"kickstart_{ts}.log")
        # self.logger = logging.getLogger('Installer')
        # self.logger.setLevel(logging.DEBUG)
        # if self.logger.handlers: self.logger.handlers.clear()
        # fh = logging.FileHandler(lp, encoding='utf-8')
        # fh.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
        # self.logger.addHandler(fh)
        # self.logger.propagate = False
        

    def _log(self, msg: str, level: str = 'info'):
        log_map = {'debug': self.logger.debug, 'info': self.logger.info, 'warning': self.logger.warning, 'error': self.logger.error}
        log_map.get(level, self.logger.info)(msg)

    def _refresh_installed_cache_full(self):
        """Полное сканирование. Вызывается при старте и ПЕРЕД рекурсией."""
        self._installed_cache = {}
        for d in importlib.metadata.distributions():
            try:
                n = d.metadata['Name'].lower().replace('-', '_')
                self._installed_cache[n] = d.version
            except: pass

    def _update_installed_cache_single(self, name: str, ver: str = None):
        """Быстрое обновление кеша для одной библиотеки."""
        n = name.lower().replace('-', '_')
        if ver: self._installed_cache[n] = ver
        else:
            try: self._installed_cache[n] = importlib.metadata.version(name)
            except: pass
    
    def get_versions(self, name: str) -> List[str]:
        ck = name.lower().replace('-', '_').replace('.', '_')
        if ck in self._versions_cache: return self._versions_cache[ck]
        cmd = [sys.executable, '-m', 'pip', 'install',
               f'--index-url=https://token:{self.token_uzer}@sberosc.ca.sbrf.ru/repo/pypi/simple',
               '--trusted-host=sberosc.ca.sbrf.ru', f'{name}==99999999']
        try:
            res = subprocess.run(cmd, capture_output=True, text=True, check=False)
            m = re.search(r'\(from versions:\s*(.*?)\s*\)', res.stderr)
            if m:
                vs = [v.strip() for v in m.group(1).split(',')]
                vs = vs[::-1]
                self._versions_cache[ck] = vs
                return vs
            return []
        except: return []

    def check_installed_version(self, name: str, constraints: List[Tuple[str, str]]) -> Tuple[bool, Optional[str]]:
        nn = name.lower().replace('-', '_')
        cv = self._installed_cache.get(nn)
        if not cv: return False, None
        if not constraints: return True, cv
        try:
            pv = packaging_version.parse(cv)
            for op, v in constraints:
                tv = packaging_version.parse(v)
                if (op == '==' and pv != tv) or (op == '>=' and pv < tv) or \
                   (op == '>' and pv <= tv) or (op == '<=' and pv > tv) or \
                   (op == '<' and pv >= tv) or (op == '!=' and pv == tv):
                    return False, cv
            return True, cv
        except: return False, cv

    def pip_download(self, package: str, version: str) -> bool:
        if not os.path.exists(self.temp_dir): os.makedirs(self.temp_dir)
        extentions = ('.whl', '.zip') if self.only_wheels else  ('.whl', '.tar.gz', '.zip')

        for f in os.listdir(self.temp_dir):
            if f.endswith(extentions): os.unlink(os.path.join(self.temp_dir, f))
        cmd = ['pip', 'download', '--no-deps', '-d', self.temp_dir,
               f'--index-url=https://token:{self.token_uzer}@sberosc.ca.sbrf.ru/repo/pypi/simple',
               '--trusted-host=sberosc.ca.sbrf.ru', f'{package}=={version}']
        
        if self.only_wheels:
            cmd.append('--only-binary=:all:')

        try:
            res = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if res.returncode == 0:
                return 0
            
            err_text = (res.stderr or res.stdout or 'Нет текста ошибки').strip()
            
            if '403' in err_text:
                self._log(f"БЛОКИРОВКА 403: Пакет {package}=={version}. Ошибка: {err_text}", 'warning')
                self._blocked_names.add(package.lower())
                return 1
            else:
                self._log(f"СБОЙ ЗАГРУЗКИ: Пакет {package}=={version}. Ошибка: {err_text}", 'error')
                return 2
        except Exception as e: 
            self._log(f"ИСКЛЮЧЕНИЕ при попытке загрузки: {package}=={version}. Ошибка: {str(e)}", 'error')
            return 2

    def find_metadata(self) -> Optional[str]:
        extentions = ('.whl', '.zip') if self.only_wheels else  ('.whl', '.tar.gz', '.zip')

        fs = [f for f in os.listdir(self.temp_dir) if f.endswith(extentions)]
        if not fs: return None
        tp = os.path.join(self.temp_dir, fs[0])
        if tp.endswith(('.whl', '.zip')):
            try:
                with zipfile.ZipFile(tp, 'r') as zf:
                    ms = [n for n in zf.namelist() if n.endswith(('METADATA', 'PKG-INFO'))]
                    if ms:
                        ms.sort(key=lambda x: 'METADATA' in x, reverse=True)
                        return zf.read(ms[0]).decode('utf-8', errors='ignore')
            except: pass
        if not self.only_wheels and tp.endswith('.tar.gz'):
            try:
                with tarfile.open(tp, 'r:gz') as tf:
                    ms = [n for n in tf.getnames() if n.endswith(('METADATA', 'PKG-INFO'))]
                    if ms:
                        ms.sort(key=lambda x: 'METADATA' in x, reverse=True)
                        f = tf.extractfile(ms[0])
                        if f: return f.read().decode('utf-8', errors='ignore')
            except: pass
        return None

    def extract_dependencies(self, content: str) -> List[str]:
        return [re.match(r'^Requires-Dist:\s*(.*)$', l.strip()).group(1) 
                for l in content.split('\n') if re.match(r'^Requires-Dist:\s*(.*)$', l.strip())]

    def parse_dependencies(self, deps: List[str]) -> List[Dict[str, Any]]:
        parsed = []
        for d in deps:
            try:
                req = Requirement(d)
                parsed.append({'package': req.name, 'original': d, 'marker': str(req.marker) if req.marker else None, 'specifier': req.specifier})
            except: pass
        return parsed

    def install(self, target: str, version_sort: str = 'asc', verbose=False) -> Tuple[bool, bool]:
        if verbose:
            print(f"\n[NORMAL MODE] Обработка: {target}")
        
        # 1. Оптимистичная попытка
        if verbose:
            print(f"  + [NORMAL MODE] Оптимистичная попытка...")
        cmd = [sys.executable, '-m', 'pip', 'install',
               f'--index-url=https://token:{self.token_uzer}@sberosc.ca.sbrf.ru/repo/pypi/simple',
               '--trusted-host=sberosc.ca.sbrf.ru', target]
        
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode == 0:
            if verbose:
                print(f"  + Успешно.")
            else:
                print(f"{target} - OK")
            try:
                main_name = Requirement(target).name
                self._update_installed_cache_single(main_name)
                v = self._installed_cache.get(main_name.lower().replace('-', '_'))
                if v: self._final_roots.append(f"{main_name}=={v}")
            except: pass
            return True, False

        # 2. Если 403 - рекурсия
        if "403" in res.stderr or "403" in res.stdout:
            print(f"  ! [NORMAL MODE] Обнаружена 403 в зависимостях '{target}'...")
            # ТОЧКА СИНХРОНИЗАЦИИ
            self._refresh_installed_cache_full()
            
            if verbose:
                print(f"  ! [NORMAL MODE] Запуск глубокого подбора...")
            success = self._deep_install(target, version_sort, prefix="  ")
            
            if not success:
                if verbose:
                    print(f"  ! [RECURSIVE MODE] Версия '{target}' заблокирована. Запуск полного поиска...")
                success = self._deep_install_fallback(target, version_sort, prefix="  ")

            if success:
                try:
                    rn = Requirement(target).name
                    self._update_installed_cache_single(rn)
                    rv = self._installed_cache.get(rn.lower().replace('-', '_'))
                    if rv: self._final_roots.append(f"{rn}=={rv}")
                    return True, True
                except: pass
        
        print(f"  X Ошибка установки {target}.")
        return False, False

    def _deep_install_fallback(self, req_str: str, version_sort: str, prefix: str = "") -> bool:
        try: req = Requirement(req_str)
        except: return False
        all_v = self.get_versions(req.name)
        if not all_v: return False
        v_parse = packaging_version.parse
        untried = [v for v in all_v if f"{req.name}=={v}" not in self._blacklist]
        if not untried: return False
        compat = [v for v in all_v if v_parse(v) in req.specifier]
        if compat:
            p_max = v_parse(max(compat, key=v_parse))
            p_min = v_parse(min(compat, key=v_parse))
        else: p_max = p_min = v_parse(all_v[0])
        newer = sorted([v for v in untried if v_parse(v) > p_max], key=v_parse)
        older = sorted([v for v in untried if v_parse(v) < p_min], key=v_parse, reverse=True)
        for v in (newer + older):
            if self._deep_install(f"{req.name}=={v}", version_sort, depth=0, prefix=prefix): return True
        return False

    def install_from_file(self, path: str, version_sort: str = 'asc', verbose=True):
        if not os.path.exists(path): return
        if verbose:
            print(f"\n[NORMAL MODE] Чтение файла: {path}")
        with open(path, 'r', encoding='utf-8') as f:
            lines = [l.strip() for l in f if l.strip() and not l.startswith('#')]

        self._final_remedies = []
        self._final_roots = []
        self._blocked_names = set()
        any_recursive = False
        errors_count = 0

        for line in lines:
            clean_req = line.split('--')[0].strip()
            if not clean_req: continue
            
            success, was_rec = self.install(clean_req, version_sort, verbose)
            if was_rec: any_recursive = True
            if not success: errors_count += 1

        if any_recursive and errors_count == 0:
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            shutil.copy2(path, f"{ts}_{os.path.basename(path)}")
            seen = set()
            with open(path, 'w', encoding='utf-8') as f:
                f.write(f"# Fixed by Kikstart on {datetime.now()}\n")
                # 1. ЛЕКАРСТВА
                for item in self._final_remedies:
                    name = item.split('==')[0].lower()
                    if name not in seen:
                        f.write(f"{item}\n")
                        seen.add(name)
                # 2. КОРНИ
                for item in self._final_roots:
                    name = item.split('==')[0].lower()
                    if name not in seen:
                        f.write(f"{item}\n")
                        seen.add(name)
            if verbose:
                print(f"\n[DONE] Файл {path} обновлен.")
        
        
        sussess = len(lines) - errors_count
        if verbose:
            self._print_final_summary(success, errors_count)
        # print(f"\n" + "="*60 + "\n=== ИТОГОВЫЙ ОТЧЕТ ===\n" + f"Успешно: {len(lines)-errors_count} | Ошибок: {errors_count}")
        # if self._blocked_names:
        #     print(f"\nЗаблокировано библиотек (403): {list(self._blocked_names)}")
        #     print("Установленные рабочие версии для них:")
        #     for name in self._blocked_names:
        #         v = self._installed_cache.get(name.lower().replace('-', '_'))
        #         if v: print(f"  {name} -> {v}")
        # print("="*60)

    def _deep_install(self, req_str: str, version_sort: str, depth: int = 0, prefix: str = "") -> bool:
        try: req = Requirement(req_str)
        except: return False
        satisfied, cv = self.check_installed_version(req.name, [(s.operator, s.version) for s in req.specifier])
        if satisfied and cv: return True
        
        all_vers = self.get_versions(req.name)
        if not all_vers: return False
        compat_vers = [v for v in all_vers if not req.specifier or packaging_version.parse(v) in req.specifier]
        if not compat_vers: return False
        if version_sort == 'desc': compat_vers.reverse()

        for ver in compat_vers:
            spec = f"{req.name}=={ver}"
            if spec in self._blacklist: continue
            print(f"{prefix}└── {spec}")
            
            if spec in self._deps_cache: deps = self._deps_cache[spec]
            else:
                dl_status = self.pip_download(req.name, ver)
                if dl_status != 0:
                    err_msg = "[403] Блокировка" if dl_status == 1 else "[ERROR] Сбой загрузки"
                    print(f"{prefix}    X {err_msg}")
                    self._blacklist.add(spec)
                    continue
                meta = self.find_metadata()
                if not meta: self._blacklist.add(spec); continue
                deps = self.parse_dependencies(self.extract_dependencies(meta)); self._deps_cache[spec] = deps
            
            ok = True
            active_deps = [d for d in deps if not d['marker'] or Marker(d['marker']).evaluate()]
            for i, d in enumerate(active_deps):
                is_last = (i == len(active_deps) - 1); new_p = prefix + ("    " if is_last else "│   ")
                if not self._deep_install(d['original'].split(';')[0].strip(), version_sort, depth + 1, prefix=new_p):
                    ok = False; break
            
            if not ok: self._blacklist.add(spec); continue
            if self._pip_install_nodeps(req.name, ver):
                # ФИКСАЦИЯ РАБОЧЕЙ ВЕРСИИ
                self._update_installed_cache_single(req.name, ver)
                # Если библиотека была в списке заблокированных И это зависимость (depth > 0)
                if depth > 0 and req.name.lower() in self._blocked_names:
                    self._final_remedies.append(f"{req.name}=={ver}")
                self._resolved_in_session.add(spec)
                return True
            else: self._blacklist.add(spec)
        return False

    def _pip_install_nodeps(self, name: str, ver: str) -> bool:
        cmd = [sys.executable, '-m', 'pip', 'install', '--no-deps',
               f'--index-url=https://token:{self.token_uzer}@sberosc.ca.sbrf.ru/repo/pypi/simple',
               '--trusted-host=sberosc.ca.sbrf.ru', f'{name}=={ver}']
        return subprocess.run(cmd, capture_output=True, text=True, check=False).returncode == 0


    def _print_final_summary(self, total_count: int, errors_count: int):
        print("\n" + "="*60 + "\n=== ИТОГОВЫЙ ОТЧЕТ ===\n" + f"Успешно: {total_count} | Ошибок: {errors_count}")
        if self._blocked_names:
            print(f"\nЗаблокировано библиотек (403): {list(self._blocked_names)}")
            print("Установленные рабочие версии для них (лекарства):")
            for name in self._blocked_names:
                v = self._installed_cache.get(name.lower().replace('-', '_'))
                if v: print(f"  {name} -> {v}")
        print("="*60) 
