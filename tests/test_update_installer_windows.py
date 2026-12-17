"""Exercise the real PowerShell installer in a disposable Windows profile."""
import json
from contextlib import closing
import base64
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import tempfile
import unittest

from scripts import build_release
from easyrag import __version__
from easyrag import updater
from easyrag.index import SCHEMA_VERSION
from scripts.sign_update import sign
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

STUB = r'''
using System;
using System.IO;
using System.Reflection;
public class Program {
  public static int Main(string[] args) {
    var name=Path.GetFileName(Assembly.GetExecutingAssembly().Location).ToLowerInvariant();
    if(name=="python.exe") {
      var health=Environment.GetEnvironmentVariable("EASYRAG_TEST_FAIL_HEALTH_AFTER");
      if(!String.IsNullOrEmpty(health)) {
        if(File.Exists(health)) return 1;
        File.WriteAllText(health,"first health check passed");
      }
      Console.WriteLine(Environment.GetEnvironmentVariable("EASYRAG_TEST_VERSION")); return 0;
    }
    if(name=="uv.exe") {
      if(args.Length>0 && args[0]=="--version") { Console.WriteLine("uv 0.11.17"); return 0; }
      var d=Path.Combine(Environment.GetEnvironmentVariable("UV_PROJECT_ENVIRONMENT"),"Scripts");
      Directory.CreateDirectory(d); File.Copy(Assembly.GetExecutingAssembly().Location,Path.Combine(d,"python.exe")); return 0;
    }
    if(name=="codex.exe") {
      if(args.Length>2 && args[1]=="marketplace" && args[2]=="list") {
        var root=Path.Combine(Environment.GetEnvironmentVariable("LOCALAPPDATA"),"EasyRAG-Plugin","marketplace").Replace("\\","\\\\");
        Console.WriteLine("{\"marketplaces\":[{\"name\":\"easyrag-local\",\"root\":\""+root+"\"}]}"); return 0;
      }
      if(args.Length>1 && args[1]=="add") {
        var flag=Environment.GetEnvironmentVariable("EASYRAG_TEST_FAIL_ONCE");
        if(!String.IsNullOrEmpty(flag) && !File.Exists(flag)) { File.WriteAllText(flag,"failed"); return 1; }
        return 0;
      }
      Console.WriteLine("{\"installed\":[{\"pluginId\":\"easyrag@easyrag-local\",\"enabled\":true,\"version\":\""+Environment.GetEnvironmentVariable("EASYRAG_TEST_VERSION")+"\"}]}"); return 0;
    }
    return 1;
  }
}
'''


@unittest.skipUnless(os.name == 'nt' and shutil.which('powershell.exe'), 'Windows PowerShell required')
class InstallerRollback(unittest.TestCase):
    def test_registration_failure_restores_market_and_preserves_library(self):
        self.check_install(fail='registration')

    def test_post_registration_failure_restores_market_and_preserves_library(self):
        self.check_install(fail='health')

    def test_success_preserves_components_and_library(self):
        self.check_install(fail=None)

    def check_install(self, fail):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1]) as tmp:
            base = Path(tmp)
            bin_dir = base / 'bin'; bin_dir.mkdir()
            cs = base / 'stub.cs'; cs.write_text(STUB, encoding='utf8')
            compiler = base / 'compile.ps1'
            compiler.write_text("param($src,$dst)\nAdd-Type -TypeDefinition (Get-Content -Raw -LiteralPath $src) -OutputAssembly $dst -OutputType ConsoleApplication\n", encoding='utf8')
            subprocess.run(['powershell.exe','-NoProfile','-File',str(compiler),str(cs),str(bin_dir/'uv.exe')], check=True, capture_output=True)
            shutil.copyfile(bin_dir/'uv.exe',bin_dir/'codex.exe')
            release_dir=base/'release'
            package=release_dir/build_release.build(release_dir)['package']
            private=Ed25519PrivateKey.generate()
            secret=base64.b64encode(private.private_bytes(serialization.Encoding.Raw,serialization.PrivateFormat.Raw,serialization.NoEncryption())).decode()
            public=base64.b64encode(private.public_key().public_bytes(serialization.Encoding.Raw,serialization.PublicFormat.Raw)).decode()
            sign(release_dir,__version__,secret,public,SCHEMA_VERSION)
            appdata = base / 'appdata'
            market = appdata / 'EasyRAG-Plugin/marketplace'
            (market/'plugins/easyrag').mkdir(parents=True)
            (market/'.easyrag-managed').write_text('0.1.100',encoding='utf8')
            (market/'keep.txt').write_text('old marketplace',encoding='utf8')
            (market/'plugins/easyrag/.mcp.json').write_text(json.dumps({'mcpServers':{'easyrag':{'env':{'PYTHONUTF8':'1','UV_PROJECT_ENVIRONMENT':'old','EASYRAG_TEST_COMPONENT':'kept'}}}}),encoding='utf8')
            library=base/'research'; library.mkdir()
            with closing(sqlite3.connect(library/'index.sqlite')) as db:
                db.execute('create table documents (id text, path text)')
                db.execute('create table vectors (document_id text, vector blob)')
                db.execute('insert into documents values (?,?)',('paper-1',str(library/'paper.pdf')))
                db.execute('insert into vectors values (?,?)',('paper-1',bytes(range(64))))
                db.commit()
            before_index=(library/'index.sqlite').read_bytes()
            (library/'paper.pdf').write_bytes(b'unchanged paper')
            env={**os.environ,'LOCALAPPDATA':str(appdata),'PATH':str(bin_dir)+os.pathsep+os.environ['PATH'],
                 'PSModulePath':str(Path(os.environ['SystemRoot'])/'system32/WindowsPowerShell/v1.0/Modules'),
                 'EASYRAG_HOME':str(library),'EASYRAG_TEST_VERSION':__version__,
                 'EASYRAG_TEST_FAIL_ONCE':str(base/'failed-once') if fail == 'registration' else '',
                 'EASYRAG_TEST_FAIL_HEALTH_AFTER':str(base/'health-once') if fail == 'health' else ''}
            def fetch(url, _limit):
                return ((release_dir/'updates.json').read_bytes() if url == updater.FEED else
                        (release_dir/'updates.json.sig').read_bytes() if url == updater.FEED+'.sig' else package.read_bytes())
            results=[]
            def install(stage):
                result=subprocess.run(['powershell.exe','-NoProfile','-NonInteractive','-File',str(stage/'Install.ps1'),'-AcceptInstall','-AutoUpgrade'],env=env,capture_output=True,text=True,encoding='utf8',errors='replace',timeout=120)
                results.append(result)
                result.check_returncode()
            if fail:
                with self.assertRaises(subprocess.CalledProcessError):
                    updater.run(appdata/'EasyRAG-Plugin',key=public,get=fetch,install=install)
            else:
                updater.run(appdata/'EasyRAG-Plugin',key=public,get=fetch,install=install)
            result=results[0]
            if fail:
                self.assertNotEqual(result.returncode,0,result.stdout+result.stderr)
                marker = base / ('failed-once' if fail == 'registration' else 'health-once')
                self.assertTrue(marker.is_file(),result.stdout+result.stderr)
                self.assertEqual((market/'.easyrag-managed').read_text(encoding='utf8'),'0.1.100')
                self.assertEqual((market/'keep.txt').read_text(encoding='utf8'),'old marketplace')
            else:
                self.assertEqual(result.returncode,0,result.stdout+result.stderr)
                self.assertEqual((market/'.easyrag-managed').read_text(encoding='utf-8-sig'),__version__)
                mcp=json.loads((market/'plugins/easyrag/.mcp.json').read_text(encoding='utf8'))
                self.assertEqual(mcp['mcpServers']['easyrag']['env']['EASYRAG_TEST_COMPONENT'],'kept')
                previous=list((appdata/'EasyRAG-Plugin').glob('previous-*'))
                self.assertEqual(len(previous),1)
                self.assertEqual((previous[0]/'keep.txt').read_text(encoding='utf8'),'old marketplace')
            self.assertEqual((library/'index.sqlite').read_bytes(),before_index)
            with closing(sqlite3.connect(f'file:{(library/"index.sqlite").as_posix()}?mode=ro',uri=True)) as db:
                self.assertEqual(db.execute('select id from documents').fetchall(),[('paper-1',)])
                self.assertEqual(db.execute('select length(vector) from vectors').fetchone(),(64,))
            self.assertEqual((library/'paper.pdf').read_bytes(),b'unchanged paper')


if __name__ == '__main__':
    unittest.main()
