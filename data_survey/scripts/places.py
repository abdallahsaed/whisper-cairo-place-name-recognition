import re
EN=[l.strip() for l in open('/tmp/dataresearch/egypt_places.txt',encoding='utf-8') if l.strip()]
GENERIC_EN={'Egypt','Egyptian','Nile','Memphis','Stanley','Rehab','Raml','Haram','Sharm','Citadel','Pyramids','Sphinx','Red Sea','Nubian','Corniche','Babylon Fortress','Kitchener','Hussein','Roda','Rhoda'}
EN_RX=[(p, re.compile(r'(?<![A-Za-z])'+re.escape(p).replace(r'\ ',r'[\s\-]+')+r'(?![A-Za-z])', re.I)) for p in EN]
# Arabic: canonical -> list of forms (normalized)
AR = {
 'Cairo':['القاهره'], 'Giza':['الجيزه'], 'Alexandria':['الاسكندريه','اسكندريه','اسكندرية'],
 'Luxor':['الاقصر'], 'Aswan':['اسوان'], 'Zamalek*':['الزمالك','زمالك'], 'Maadi':['المعادي'],
 'Heliopolis':['مصر الجديده'], 'Tahrir*':['التحرير'], 'Mohandessin*':['المهندسين'], 'Dokki':['الدقي'],
 'Shubra':['شبرا'], 'Haram*':['الهرم','الاهرامات','الاهرام'], 'Mokattam':['المقطم'], 'Nasr City':['مدينه نصر'],
 'Tagamoa':['التجمع','التجمع الخامس'], 'Khan el Khalili':['خان الخليلي'], 'Azhar*':['الازهر'], 'Hussein*':['الحسين','سيدنا الحسين'],
 'Downtown':['وسط البلد'], 'Ramses*':['رمسيس'], 'Helwan':['حلوان'], 'Sheikh Zayed':['الشيخ زايد'],
 '6th October*':['اكتوبر','6 اكتوبر','سته اكتوبر'], 'Sinai':['سيناء','سينا'], 'Hurghada':['الغردقه','غردقه'],
 'Sharm el Sheikh':['شرم الشيخ'], 'Dahab*':['دهب'], 'Siwa':['سيوه','واحه سيوه'], 'Port Said':['بورسعيد','بور سعيد'],
 'Suez':['السويس'], 'Ismailia':['الاسماعيليه'], 'Fayoum':['الفيوم'], 'Minya':['المنيا'], 'Asyut':['اسيوط'], 'Sohag':['سوهاج'],
 'Qena':['قنا'], 'Mansoura':['المنصوره'], 'Tanta':['طنطا'], 'Zagazig':['الزقازيق'], 'Damietta':['دمياط'], 'Imbaba':['امبابه'],
 'Ain Shams':['عين شمس'], 'Abbasiya':['العباسيه'], 'Ataba':['العتبه'], 'Sayeda Zeinab':['السيده زينب'], 'Mataria':['المطريه'],
 'Shorouk*':['الشروق'], 'Rehab':['الرحاب'], 'Madinaty*':['مدينتي'], 'Obour*':['العبور'], 'Sokhna':['السخنه'], 'Gouna':['الجونه'],
 'Marsa Alam':['مرسي علم'], 'Matrouh':['مرسي مطروح','مطروح*X'], 'Alamein':['العلمين'], 'Nile*':['النيل'], 'Garden City':['جاردن سيتي'],
 'Sphinx*':['ابو الهول'], 'Saqqara':['سقاره'], 'Karnak':['الكرنك'], 'Abu Simbel':['ابو سمبل'], 'Valley of Kings':['وادي الملوك'],
 'Citadel*':['القلعه'], 'Manial':['المنيل'], 'Agouza':['العجوزه'], 'Bulaq':['بولاق'], 'Faisal*':['فيصل'], 'Katameya':['القطاميه'],
 'Zeitoun*':['الزيتون'], 'Korba':['الكوربه'], 'Fustat':['الفسطاط'], 'Moez*':['المعز','شارع المعز'], 'Red Sea':['البحر الاحمر'],
 'Nubia':['النوبه'], 'Egypt(generic)*':['مصر'],
}
AMBIG_AR={k for k in AR if k.endswith('*')}
def norm_ar(s):
    s=re.sub(r'[\u064B-\u0652\u0640\u0670]','',s)
    s=re.sub('[أإآٱ]','ا',s); s=s.replace('ة','ه').replace('ى','ي')
    return s
NOPREFIX={'قنا','سينا','سيناء','دهب','زايد'}
AR_RX=[]
for k,forms in AR.items():
    alts='|'.join(re.escape(f).replace(r'\ ',r'\s+') for f in sorted(forms,key=len,reverse=True))
    forms=[f for f in forms if not f.endswith('*X')]
    pre=[f for f in forms if f not in NOPREFIX]; nop=[f for f in forms if f in NOPREFIX]
    parts=[]
    if pre: parts.append(r'(?:[وبلفك]{0,2})(?:'+'|'.join(re.escape(f).replace(r'\ ',r'\s+') for f in sorted(pre,key=len,reverse=True))+')')
    if nop: parts.append(r'(?<!ابن )(?<!بن )(?:'+'|'.join(re.escape(f) for f in nop)+')')
    AR_RX.append((k, re.compile(r'(?<![\u0621-\u064A])(?:'+'|'.join(parts)+r')(?![\u0621-\u064A])')))
def find(text):
    hits=[]
    if not isinstance(text,str): return hits
    for p,rx in EN_RX:
        if rx.search(text): hits.append(('en',p))
    t=norm_ar(text)
    for k,rx in AR_RX:
        if rx.search(t): hits.append(('ar',k))
    return hits
def is_specific(h):
    lang,p=h
    if lang=='en': return p not in GENERIC_EN
    return p not in AMBIG_AR
