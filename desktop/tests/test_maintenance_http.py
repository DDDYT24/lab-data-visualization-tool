"""The desktop maintenance bridge rejects foreign origins, tokens and arbitrary paths."""
import json
import urllib.request
import urllib.error
import unittest
from pathlib import Path
from types import SimpleNamespace
import test_maintenance
import maintenance
import installation
from preferences import Preferences

class MaintenanceHttpTests(unittest.TestCase):
    def setUp(self):
        test_maintenance.MaintenanceTests.setUp(self)
        self.service=Preferences(self.owner/'preferences.json','http://127.0.0.1:42005',self.profile.identifier)
        self.service.maintenance=maintenance.Maintenance(self.owner,self.owner,self.payload)
        self.bridge=self.service.descriptor()

    def tearDown(self):
        self.service.close();test_maintenance.MaintenanceTests.tearDown(self)

    def request(self,path,value=None,origin=None,token=None):
        url=self.bridge['url'].removesuffix('/preferences')+path
        headers={'Origin':origin or self.service.origin,'X-LabViz-Desktop':token or self.bridge['token'],'Content-Type':'application/json'}
        req=urllib.request.Request(url,headers=headers,data=None if value is None else json.dumps(value).encode())
        try:
            with urllib.request.urlopen(req,timeout=5) as response:return response.status,dict(response.headers),json.load(response)
        except urllib.error.HTTPError as response:return response.code,dict(response.headers),json.load(response)

    def test_foreign_origin_and_token_cannot_start_or_inspect_jobs(self):
        status,headers,_=self.request('/maintenance/submit',{'action':'backup'},origin='https://example.invalid')
        self.assertEqual(status,403);self.assertNotIn('Access-Control-Allow-Origin',headers)
        self.assertEqual(self.request('/maintenance/status',token='invalid')[0],403)
        self.assertIsNone(self.service.maintenance.pending)

    def test_only_fixed_operations_and_owned_backup_identifiers_are_accepted(self):
        self.assertEqual(self.request('/maintenance/submit',{'action':'restore','backupId':'C:/other'})[0],409)
        self.assertEqual(self.request('/maintenance/submit',{'action':'run','command':'cmd.exe'})[0],409)
        self.assertEqual(self.request('/maintenance/submit',{'action':'backup'})[0],202)
        self.assertEqual(self.request('/maintenance/submit',{'action':'backup'})[0],409)

    def test_the_page_asks_for_a_folder_and_names_none(self):
        self.assertFalse(self.request('/maintenance/status')[2]['canChoose'])
        self.assertEqual(self.request('/maintenance/submit-outside',{'action':'backup'})[0],409)
        place=self.root/'usb';place.mkdir();self.service.maintenance.dialog=SimpleNamespace(ask_folder=lambda title:str(place))
        self.assertTrue(self.request('/maintenance/status')[2]['canChoose'])
        for value in ({'action':'backup','outside':'C:/other'},{'action':'verify'},{'outside':'C:/other'}):
            self.assertEqual(self.request('/maintenance/submit-outside',value)[0],409)
        self.assertEqual(self.request('/maintenance/submit',{'action':'backup','outside':'C:/other'})[0],409)
        status,_,answer=self.request('/maintenance/submit-outside',{'action':'restore'})
        self.assertEqual((status,answer['code']),(409,'backup-not-found'))
        status,_,answer=self.request('/maintenance/submit-outside',{'action':'backup'})
        self.assertEqual((status,answer['state']),(202,'waiting'))

    def test_copies_are_listed_with_their_size_and_deleted_one_by_one(self):
        kept=Path(maintenance.backup(self.owner,self.payload)['backupDirectory'])
        left=Path(maintenance.backup(self.owner,self.payload,'upgrade')['backupDirectory'])
        aside=self.profile.root/('data.retained-'+'c'*32);(aside/'objects').mkdir(parents=True);(aside/'objects/x').write_bytes(b'x'*1000)
        cut=self.owner/'backups'/('d'*32);cut.mkdir();(cut/'part').write_bytes(b'part')
        (self.owner/'backups/notes').mkdir()
        status,_,space=self.request('/maintenance/space')
        self.assertEqual(status,200)
        self.assertEqual({row['id']:row['reason'] for row in space['copies']},{'backups/'+kept.name:'user','backups/'+left.name:'upgrade',
            'backups/'+'d'*32:'unfinished','appdata/LabVizV23/data.retained-'+'c'*32:'set-aside'})
        sizes={row['reason']:row['bytes'] for row in space['copies']}
        self.assertEqual((sizes['set-aside'],sizes['unfinished']),(1000,4))
        self.assertEqual(sizes['user'],sum(f.stat().st_size for f in kept.rglob('*') if f.is_file()))
        self.assertGreater(space['totalBytes'],sum(sizes.values()))
        maintenance.verify(left,self.payload)

        before=(self.profile.data/'labviz.db').read_bytes()
        for row in space['copies']:
            if row['reason']!='user':
                status,_,after=self.request('/maintenance/delete-copy',{'id':row['id']})
                self.assertEqual(status,200);self.assertNotIn(row['id'],{other['id'] for other in after['copies']})
        self.assertEqual([row['reason'] for row in after['copies']],['user'])
        self.assertFalse(left.exists() or aside.exists() or cut.exists())
        maintenance.verify(kept,self.payload);self.assertEqual((self.profile.data/'labviz.db').read_bytes(),before)

    def test_nothing_but_a_listed_copy_can_be_deleted_and_not_during_an_operation(self):
        kept=Path(maintenance.backup(self.owner,self.payload)['backupDirectory'])
        for identifier in ('appdata/LabVizV23/data','backups','backups/../session','session','C:/Windows','','backups/'+'e'*32,None,7):
            self.assertEqual(self.request('/maintenance/delete-copy',{'id':identifier})[0],409)
        self.assertEqual(self.request('/maintenance/delete-copy',{'id':'backups/'+kept.name},token='invalid')[0],403)
        self.service.maintenance.submit({'action':'verify','backupId':kept.name})
        self.assertEqual(self.request('/maintenance/delete-copy',{'id':'backups/'+kept.name})[0],409)
        maintenance.verify(kept,self.payload);self.assertTrue((self.owner/'session/checkpoint.json').exists())

    def test_partial_copy_cannot_be_selected_and_default_selection_is_explicit(self):
        self.assertEqual(self.request('/maintenance/select-copy',{'copyId':'a'*32})[0],409)
        self.assertFalse((self.owner/'profile-selection.json').exists())
        self.assertEqual(self.request('/maintenance/select-copy',{'copyId':None})[0],200)

    def test_all_completed_copies_remain_selectable_after_later_operations(self):
        directory=test_maintenance.MaintenanceTests.make_backup(self)
        first=maintenance.restore(directory,self.owner,self.payload)
        second=maintenance.restore(directory,self.owner,self.payload)
        before=(self.profile.data/'labviz.db').read_bytes()
        for item in (first,second,first):
            status,_,response=self.request('/maintenance/select-copy',{'copyId':item['copyId']})
            self.assertEqual(status,200);self.assertEqual(response['nextCopyId'],item['copyId'])
            self.assertEqual(installation.selected(self.owner),maintenance.restored_copy(self.owner,item['copyId']))
        status,_,response=self.request('/maintenance/status')
        self.assertEqual(status,200);profiles=response['profiles']
        self.assertEqual({row['copyId'] for row in profiles['copies']},{first['copyId'],second['copyId']})
        self.assertIsNone(profiles['activeCopyId']);self.assertEqual(profiles['nextCopyId'],first['copyId'])
        active=maintenance.Maintenance(maintenance.restored_copy(self.owner,first['copyId']),self.owner,self.payload)
        self.assertEqual(active.profile_status()['activeCopyId'],first['copyId'])
        self.assertEqual(self.request('/maintenance/select-copy',{'copyId':None})[0],200)
        self.assertEqual(installation.selected(self.owner),self.owner)
        self.assertEqual((self.profile.data/'labviz.db').read_bytes(),before)

    def test_selection_failure_or_busy_operation_keeps_the_previous_choice(self):
        directory=test_maintenance.MaintenanceTests.make_backup(self)
        copy=maintenance.restore(directory,self.owner,self.payload)
        self.assertEqual(self.request('/maintenance/select-copy',{'copyId':copy['copyId']})[0],200)
        before=(self.owner/'profile-selection.json').read_bytes()
        self.assertEqual(self.request('/maintenance/select-copy',{'copyId':'b'*32})[0],409)
        self.assertEqual(self.request('/maintenance/submit',{'action':'backup'})[0],202)
        self.assertEqual(self.request('/maintenance/select-copy',{'copyId':None})[0],409)
        self.assertEqual((self.owner/'profile-selection.json').read_bytes(),before)

    def test_incomplete_copy_is_preserved_and_reported_without_blocking_valid_copies(self):
        path=self.owner/'restored-profiles'/('a'*32);path.mkdir(parents=True)
        (path/'partial.txt').write_bytes(b'keep')
        status,_,response=self.request('/maintenance/status')
        self.assertEqual(status,200);self.assertEqual(response['profiles']['copies'],[])
        self.assertEqual(response['profiles']['unavailableCopies'],1)
        self.assertEqual((path/'partial.txt').read_bytes(),b'keep')

if __name__=='__main__':unittest.main()
