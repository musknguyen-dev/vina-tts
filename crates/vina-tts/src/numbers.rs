//! Numbers, times, percentages and amounts of money in words, for the
//! languages of [`crate::langs`]. The network reads letters well but guesses at
//! digits. Japanese it reads right as it is.
//!
//! Endings that depend on the noun that follows are not known here: numbers
//! take the form used for counting.

use std::sync::LazyLock;

use regex::Regex;

struct Words {
    code: &'static str,
    /// 0 to 19. In these lists `_` is a space.
    ones: &'static str,
    /// 20, 30 ... 90.
    tens: &'static str,
    /// 100, 200 ... 900.
    hundreds: &'static str,
    /// Between tens and ones. After `<` the ones come first.
    and: &'static str,
    /// Between hundreds and the rest.
    then: &'static str,
    /// Thousand, million, billion: `one;forms for more`. The forms are
    /// separated by `|`; `+` joins them to the number, `*` makes it feminine.
    scales: [&'static str; 3],
    /// What becomes of the last word of a number: in feminine, and before a scale.
    feminine: &'static str,
    before: &'static str,
    /// The decimal mark, percent, "9 o'clock", "9:30", minus.
    point: &'static str,
    percent: &'static str,
    clock: [&'static str; 2],
    minus: &'static str,
    dollar: &'static str,
    euro: &'static str,
}

macro_rules! words {
    ($($code:literal: $ones:literal, $tens:literal, $hundreds:literal, $and:literal, $then:literal,
       [$k:literal, $m:literal, $b:literal], $feminine:literal, $before:literal,
       $point:literal, $percent:literal, [$sharp:literal, $clock:literal], $minus:literal, $dollar:literal, $euro:literal;)*) => {
        &[$(Words {
            code: $code, ones: $ones, tens: $tens, hundreds: $hundreds, and: $and, then: $then, scales: [$k, $m, $b],
            feminine: $feminine, before: $before, point: $point, percent: $percent, clock: [$sharp, $clock],
            minus: $minus, dollar: $dollar, euro: $euro,
        }),*]
    };
}

#[rustfmt::skip]
const WORDS: &[Words] = words! {
    "en": "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen",
        "twenty thirty forty fifty sixty seventy eighty ninety",
        "one_hundred two_hundred three_hundred four_hundred five_hundred six_hundred seven_hundred eight_hundred nine_hundred", "-", " ",
        ["one thousand;thousand", "one million;million", "one billion;billion"], "", "",
        "point", "percent", ["{h} o'clock", "{h} {m}"], "minus", "dollar|dollars", "euro|euros";
    "de": "null eins zwei drei vier fünf sechs sieben acht neun zehn elf zwölf dreizehn vierzehn fünfzehn sechzehn siebzehn achtzehn neunzehn",
        "zwanzig dreißig vierzig fünfzig sechzig siebzig achtzig neunzig",
        "einhundert zweihundert dreihundert vierhundert fünfhundert sechshundert siebenhundert achthundert neunhundert", "<und", "",
        ["eintausend;+tausend", "eine Million;Millionen", "eine Milliarde;Milliarden"], "", "eins>ein",
        "Komma", "Prozent", ["{h} Uhr", "{h} Uhr {m}"], "minus", "Dollar", "Euro";
    "nl": "nul een twee drie vier vijf zes zeven acht negen tien elf twaalf dertien veertien vijftien zestien zeventien achttien negentien",
        "twintig dertig veertig vijftig zestig zeventig tachtig negentig",
        "honderd tweehonderd driehonderd vierhonderd vijfhonderd zeshonderd zevenhonderd achthonderd negenhonderd", "<en", " ",
        ["duizend;+duizend", "een miljoen;miljoen", "een miljard;miljard"], "", "",
        "komma", "procent", ["{h} uur", "{h} uur {m}"], "min", "dollar", "euro";
    "da": "nul en to tre fire fem seks syv otte ni ti elleve tolv tretten fjorten femten seksten sytten atten nitten",
        "tyve tredive fyrre halvtreds tres halvfjerds firs halvfems",
        "et_hundrede to_hundrede tre_hundrede fire_hundrede fem_hundrede seks_hundrede syv_hundrede otte_hundrede ni_hundrede", "< og ", " og ",
        ["et tusind;tusind", "en million;millioner", "en milliard;milliarder"], "", "",
        "komma", "procent", ["{h}", "{h} {m}"], "minus", "dollar", "euro";
    "sv": "noll ett två tre fyra fem sex sju åtta nio tio elva tolv tretton fjorton femton sexton sjutton arton nitton",
        "tjugo trettio fyrtio femtio sextio sjuttio åttio nittio",
        "etthundra tvåhundra trehundra fyrahundra femhundra sexhundra sjuhundra åttahundra niohundra", "", "",
        ["ett tusen;+tusen", "en miljon;miljoner", "en miljard;miljarder"], "", "",
        "komma", "procent", ["{h}", "{h} och {m}"], "minus", "dollar", "euro";
    "fr": "zéro un deux trois quatre cinq six sept huit neuf dix onze douze treize quatorze quinze seize dix-sept dix-huit dix-neuf",
        "vingt trente quarante cinquante soixante soixante quatre-vingt quatre-vingt",
        "cent deux_cents trois_cents quatre_cents cinq_cents six_cents sept_cents huit_cents neuf_cents", "-", " ",
        ["mille;mille", "un million;millions", "un milliard;milliards"], "", "cents>cent quatre-vingts>quatre-vingt",
        "virgule", "pour cent", ["{h} heures", "{h} heures {m}"], "moins", "dollar|dollars", "euro|euros";
    "es": "cero uno dos tres cuatro cinco seis siete ocho nueve diez once doce trece catorce quince dieciséis diecisiete dieciocho diecinueve",
        "veinte treinta cuarenta cincuenta sesenta setenta ochenta noventa",
        "ciento doscientos trescientos cuatrocientos quinientos seiscientos setecientos ochocientos novecientos", " y ", " ",
        ["mil;mil", "un millón;millones", "mil millones;mil millones"], "", "uno>un veintiuno>veintiún",
        "coma", "por ciento", ["{h} en punto", "{h} y {m}"], "menos", "dólar|dólares", "euro|euros";
    "pt": "zero um dois três quatro cinco seis sete oito nove dez onze doze treze quatorze quinze dezesseis dezessete dezoito dezenove",
        "vinte trinta quarenta cinquenta sessenta setenta oitenta noventa",
        "cento duzentos trezentos quatrocentos quinhentos seiscentos setecentos oitocentos novecentos", " e ", " e ",
        ["mil;mil", "um milhão;milhões", "um bilhão;bilhões"], "", "",
        "vírgula", "por cento", ["{h} horas", "{h} e {m}"], "menos", "dólar|dólares", "euro|euros";
    "it": "zero uno due tre quattro cinque sei sette otto nove dieci undici dodici tredici quattordici quindici sedici diciassette diciotto diciannove",
        "venti trenta quaranta cinquanta sessanta settanta ottanta novanta",
        "cento duecento trecento quattrocento cinquecento seicento settecento ottocento novecento", "", "",
        ["mille;+mila", "un milione;milioni", "un miliardo;miliardi"], "", "",
        "virgola", "per cento", ["{h} in punto", "{h} e {m}"], "meno", "dollaro|dollari", "euro";
    "ro": "zero unu doi trei patru cinci șase șapte opt nouă zece unsprezece doisprezece treisprezece paisprezece cincisprezece șaisprezece șaptesprezece optsprezece nouăsprezece",
        "douăzeci treizeci patruzeci cincizeci șaizeci șaptezeci optzeci nouăzeci",
        "o_sută două_sute trei_sute patru_sute cinci_sute șase_sute șapte_sute opt_sute nouă_sute", " și ", " ",
        ["o mie;*mii|de mii", "un milion;*milioane|de milioane", "un miliard;*miliarde|de miliarde"], "unu>una doi>două doisprezece>douăsprezece", "",
        "virgulă", "la sută", ["{h}", "{h} și {m}"], "minus", "dolari|de dolari", "euro|de euro";
    "ru": "ноль один два три четыре пять шесть семь восемь девять десять одиннадцать двенадцать тринадцать четырнадцать пятнадцать шестнадцать семнадцать восемнадцать девятнадцать",
        "двадцать тридцать сорок пятьдесят шестьдесят семьдесят восемьдесят девяносто",
        "сто двести триста четыреста пятьсот шестьсот семьсот восемьсот девятьсот", " ", " ",
        ["тысяча;*тысяча|тысячи|тысяч", "миллион;миллион|миллиона|миллионов", "миллиард;миллиард|миллиарда|миллиардов"], "один>одна два>две", "",
        "запятая", "процент|процента|процентов", ["{h} ноль ноль", "{h} {m}"], "минус", "доллар|доллара|долларов", "евро";
    "uk": "нуль один два три чотири п'ять шість сім вісім дев'ять десять одинадцять дванадцять тринадцять чотирнадцять п'ятнадцять шістнадцять сімнадцять вісімнадцять дев'ятнадцять",
        "двадцять тридцять сорок п'ятдесят шістдесят сімдесят вісімдесят дев'яносто",
        "сто двісті триста чотириста п'ятсот шістсот сімсот вісімсот дев'ятсот", " ", " ",
        ["тисяча;*тисяча|тисячі|тисяч", "мільйон;мільйон|мільйони|мільйонів", "мільярд;мільярд|мільярди|мільярдів"], "один>одна два>дві", "",
        "кома", "відсоток|відсотки|відсотків", ["{h} нуль нуль", "{h} {m}"], "мінус", "долар|долари|доларів", "євро";
    "pl": "zero jeden dwa trzy cztery pięć sześć siedem osiem dziewięć dziesięć jedenaście dwanaście trzynaście czternaście piętnaście szesnaście siedemnaście osiemnaście dziewiętnaście",
        "dwadzieścia trzydzieści czterdzieści pięćdziesiąt sześćdziesiąt siedemdziesiąt osiemdziesiąt dziewięćdziesiąt",
        "sto dwieście trzysta czterysta pięćset sześćset siedemset osiemset dziewięćset", " ", " ",
        ["tysiąc;tysiąc|tysiące|tysięcy", "milion;milion|miliony|milionów", "miliard;miliard|miliardy|miliardów"], "", "",
        "przecinek", "procent", ["{h} zero zero", "{h} {m}"], "minus", "dolar|dolary|dolarów", "euro";
    "cs": "nula jedna dva tři čtyři pět šest sedm osm devět deset jedenáct dvanáct třináct čtrnáct patnáct šestnáct sedmnáct osmnáct devatenáct",
        "dvacet třicet čtyřicet padesát šedesát sedmdesát osmdesát devadesát",
        "sto dvě_stě tři_sta čtyři_sta pět_set šest_set sedm_set osm_set devět_set", " ", " ",
        ["tisíc;tisíc|tisíce|tisíc", "milion;milion|miliony|milionů", "miliarda;*miliarda|miliardy|miliard"], "dva>dvě", "",
        "celá", "procento|procenta|procent", ["{h} hodin", "{h} {m}"], "minus", "dolar|dolary|dolarů", "euro|eura|eur";
    "sk": "nula jeden dva tri štyri päť šesť sedem osem deväť desať jedenásť dvanásť trinásť štrnásť pätnásť šestnásť sedemnásť osemnásť devätnásť",
        "dvadsať tridsať štyridsať päťdesiat šesťdesiat sedemdesiat osemdesiat deväťdesiat",
        "sto dvesto tristo štyristo päťsto šesťsto sedemsto osemsto deväťsto", "", " ",
        ["tisíc;tisíc", "milión;milión|milióny|miliónov", "miliarda;*miliarda|miliardy|miliárd"], "jeden>jedna dva>dve", "",
        "celá", "percento|percentá|percent", ["{h} hodín", "{h} {m}"], "mínus", "dolár|doláre|dolárov", "euro|eurá|eur";
    "bg": "нула едно две три четири пет шест седем осем девет десет единадесет дванадесет тринадесет четиринадесет петнадесет шестнадесет седемнадесет осемнадесет деветнадесет",
        "двадесет тридесет четиридесет петдесет шестдесет седемдесет осемдесет деветдесет",
        "сто двеста триста четиристотин петстотин шестстотин седемстотин осемстотин деветстотин", " и ", " ",
        ["хиляда;хиляди", "един милион;милиона", "един милиард;милиарда"], "", "",
        "запетая", "процент|процента", ["{h} часа", "{h} и {m}"], "минус", "долар|долара", "евро";
    "hr": "nula jedan dva tri četiri pet šest sedam osam devet deset jedanaest dvanaest trinaest četrnaest petnaest šesnaest sedamnaest osamnaest devetnaest",
        "dvadeset trideset četrdeset pedeset šezdeset sedamdeset osamdeset devedeset",
        "sto dvjesto tristo četiristo petsto šeststo sedamsto osamsto devetsto", " ", " ",
        ["tisuću;*tisuća|tisuće|tisuća", "milijun;milijun|milijuna|milijuna", "milijarda;*milijarda|milijarde|milijardi"], "jedan>jedna dva>dvije", "",
        "zarez", "posto", ["{h} sati", "{h} i {m}"], "minus", "dolar|dolara|dolara", "euro|eura|eura";
    "sl": "nič ena dva tri štiri pet šest sedem osem devet deset enajst dvanajst trinajst štirinajst petnajst šestnajst sedemnajst osemnajst devetnajst",
        "dvajset trideset štirideset petdeset šestdeset sedemdeset osemdeset devetdeset",
        "sto dvesto tristo štiristo petsto šeststo sedemsto osemsto devetsto", "<in", " ",
        ["tisoč;tisoč", "milijon;milijon|milijona|milijone|milijonov", "milijarda;*milijarda|milijardi|milijarde|milijard"], "dva>dve", "",
        "vejica", "odstotek|odstotka|odstotki|odstotkov", ["{h}", "{h} {m}"], "minus", "dolar|dolarja|dolarji|dolarjev", "evro|evra|evri|evrov";
    "lt": "nulis vienas du trys keturi penki šeši septyni aštuoni devyni dešimt vienuolika dvylika trylika keturiolika penkiolika šešiolika septyniolika aštuoniolika devyniolika",
        "dvidešimt trisdešimt keturiasdešimt penkiasdešimt šešiasdešimt septyniasdešimt aštuoniasdešimt devyniasdešimt",
        "šimtas du_šimtai trys_šimtai keturi_šimtai penki_šimtai šeši_šimtai septyni_šimtai aštuoni_šimtai devyni_šimtai", " ", " ",
        ["tūkstantis;tūkstantis|tūkstančiai|tūkstančių", "milijonas;milijonas|milijonai|milijonų", "milijardas;milijardas|milijardai|milijardų"], "", "",
        "kablelis", "procentas|procentai|procentų", ["{h} valanda", "{h} {m}"], "minus", "doleris|doleriai|dolerių", "euras|eurai|eurų";
    "lv": "nulle viens divi trīs četri pieci seši septiņi astoņi deviņi desmit vienpadsmit divpadsmit trīspadsmit četrpadsmit piecpadsmit sešpadsmit septiņpadsmit astoņpadsmit deviņpadsmit",
        "divdesmit trīsdesmit četrdesmit piecdesmit sešdesmit septiņdesmit astoņdesmit deviņdesmit",
        "simts divi_simti trīs_simti četri_simti pieci_simti seši_simti septiņi_simti astoņi_simti deviņi_simti", " ", " ",
        ["tūkstotis;tūkstotis|tūkstoši", "miljons;miljons|miljoni", "miljards;miljards|miljardi"], "", "",
        "komats", "procents|procenti", ["{h}", "{h} {m}"], "mīnus", "dolārs|dolāri", "eiro";
    "el": "μηδέν ένα δύο τρία τέσσερα πέντε έξι επτά οκτώ εννέα δέκα έντεκα δώδεκα δεκατρία δεκατέσσερα δεκαπέντε δεκαέξι δεκαεπτά δεκαοκτώ δεκαεννέα",
        "είκοσι τριάντα σαράντα πενήντα εξήντα εβδομήντα ογδόντα ενενήντα",
        "εκατόν διακόσια τριακόσια τετρακόσια πεντακόσια εξακόσια επτακόσια οκτακόσια εννιακόσια", " ", " ",
        ["χίλια;*χιλιάδες", "ένα εκατομμύριο;εκατομμύρια", "ένα δισεκατομμύριο;δισεκατομμύρια"], "ένα>μία τρία>τρεις τέσσερα>τέσσερις δεκατρία>δεκατρείς δεκατέσσερα>δεκατέσσερις", "",
        "κόμμα", "τοις εκατό", ["{h}", "{h} και {m}"], "μείον", "δολάριο|δολάρια", "ευρώ";
    "et": "null üks kaks kolm neli viis kuus seitse kaheksa üheksa kümme üksteist kaksteist kolmteist neliteist viisteist kuusteist seitseteist kaheksateist üheksateist",
        "kakskümmend kolmkümmend nelikümmend viiskümmend kuuskümmend seitsekümmend kaheksakümmend üheksakümmend",
        "sada kakssada kolmsada nelisada viissada kuussada seitsesada kaheksasada üheksasada", " ", " ",
        ["tuhat;tuhat", "üks miljon;miljonit", "üks miljard;miljardit"], "", "",
        "koma", "protsent|protsenti", ["{h}", "{h} {m}"], "miinus", "dollar|dollarit", "euro|eurot";
    "fi": "nolla yksi kaksi kolme neljä viisi kuusi seitsemän kahdeksan yhdeksän kymmenen yksitoista kaksitoista kolmetoista neljätoista viisitoista kuusitoista seitsemäntoista kahdeksantoista yhdeksäntoista",
        "kaksikymmentä kolmekymmentä neljäkymmentä viisikymmentä kuusikymmentä seitsemänkymmentä kahdeksankymmentä yhdeksänkymmentä",
        "sata kaksisataa kolmesataa neljäsataa viisisataa kuusisataa seitsemänsataa kahdeksansataa yhdeksänsataa", "", "",
        ["tuhat;+tuhatta", "miljoona;miljoonaa", "miljardi;miljardia"], "", "",
        "pilkku", "prosentti|prosenttia", ["{h}", "{h} {m}"], "miinus", "dollari|dollaria", "euro|euroa";
    "hu": "nulla egy kettő három négy öt hat hét nyolc kilenc tíz tizenegy tizenkettő tizenhárom tizennégy tizenöt tizenhat tizenhét tizennyolc tizenkilenc",
        "húsz harminc negyven ötven hatvan hetven nyolcvan kilencven",
        "száz kétszáz háromszáz négyszáz ötszáz hatszáz hétszáz nyolcszáz kilencszáz", "", "",
        ["ezer;+ezer", "egymillió;+millió", "egymilliárd;+milliárd"], "", "kettő>két",
        "egész", "százalék", ["{h} óra", "{h} óra {m}"], "mínusz", "dollár", "euró";
    "tr": "sıfır bir iki üç dört beş altı yedi sekiz dokuz on on_bir on_iki on_üç on_dört on_beş on_altı on_yedi on_sekiz on_dokuz",
        "yirmi otuz kırk elli altmış yetmiş seksen doksan",
        "yüz iki_yüz üç_yüz dört_yüz beş_yüz altı_yüz yedi_yüz sekiz_yüz dokuz_yüz", " ", " ",
        ["bin;bin", "bir milyon;milyon", "bir milyar;milyar"], "", "",
        "virgül", "yüzde", ["{h}", "{h} {m}"], "eksi", "dolar", "euro";
    "id": "nol satu dua tiga empat lima enam tujuh delapan sembilan sepuluh sebelas dua_belas tiga_belas empat_belas lima_belas enam_belas tujuh_belas delapan_belas sembilan_belas",
        "dua_puluh tiga_puluh empat_puluh lima_puluh enam_puluh tujuh_puluh delapan_puluh sembilan_puluh",
        "seratus dua_ratus tiga_ratus empat_ratus lima_ratus enam_ratus tujuh_ratus delapan_ratus sembilan_ratus", " ", " ",
        ["seribu;ribu", "satu juta;juta", "satu miliar;miliar"], "", "",
        "koma", "persen", ["{h}", "{h} {m}"], "minus", "dolar", "euro";
    "ar": "صفر واحد اثنان ثلاثة أربعة خمسة ستة سبعة ثمانية تسعة عشرة أحد_عشر اثنا_عشر ثلاثة_عشر أربعة_عشر خمسة_عشر ستة_عشر سبعة_عشر ثمانية_عشر تسعة_عشر",
        "عشرون ثلاثون أربعون خمسون ستون سبعون ثمانون تسعون",
        "مئة مئتان ثلاثمئة أربعمئة خمسمئة ستمئة سبعمئة ثمانمئة تسعمئة", "< و", " و",
        ["ألف;ألفان|آلاف|ألف", "مليون;مليونان|ملايين|مليون", "مليار;ملياران|مليارات|مليار"], "", "",
        "فاصلة", "بالمئة", ["{h}", "{h} و{m} دقيقة"], "ناقص", "دولار", "يورو";
    "hi": "", "", "", "", "", ["हज़ार;हज़ार", "लाख;लाख", "करोड़;करोड़"], "", "",
        "दशमलव", "प्रतिशत", ["{h} बजे", "{h} बजकर {m} मिनट"], "माइनस", "डॉलर", "यूरो";
    "ko": "", "", "", "", "", ["", "", ""], "", "",
        "점", "퍼센트", ["{h} 시", "{h} 시 {m} 분"], "마이너스", "달러", "유로";
};

#[rustfmt::skip]
const HINDI: &str = "शून्य एक दो तीन चार पाँच छह सात आठ नौ दस ग्यारह बारह तेरह चौदह पंद्रह सोलह सत्रह अठारह उन्नीस बीस इक्कीस बाईस तेईस चौबीस \
    पच्चीस छब्बीस सत्ताईस अट्ठाईस उनतीस तीस इकतीस बत्तीस तैंतीस चौंतीस पैंतीस छत्तीस सैंतीस अड़तीस उनतालीस चालीस इकतालीस बयालीस तैंतालीस चौवालीस \
    पैंतालीस छियालीस सैंतालीस अड़तालीस उनचास पचास इक्यावन बावन तिरपन चौवन पचपन छप्पन सत्तावन अट्ठावन उनसठ साठ इकसठ बासठ तिरसठ चौंसठ \
    पैंसठ छियासठ सड़सठ अड़सठ उनहत्तर सत्तर इकहत्तर बहत्तर तिहत्तर चौहत्तर पचहत्तर छिहत्तर सतहत्तर अठहत्तर उन्यासी अस्सी इक्यासी बयासी तिरासी चौरासी \
    पचासी छियासी सत्तासी अट्ठासी नवासी नब्बे इक्यानवे बानवे तिरानवे चौरानवे पचानवे छियानवे सत्तानवे अट्ठानवे निन्यानवे";
/// Hours in Arabic and Polish are ordinal.
#[rustfmt::skip]
const HOURS: [(&str, &str); 2] = [
    ("ar", "الثانية_عشرة الواحدة الثانية الثالثة الرابعة الخامسة السادسة السابعة الثامنة التاسعة العاشرة الحادية_عشرة"),
    ("pl", "zero pierwsza druga trzecia czwarta piąta szósta siódma ósma dziewiąta dziesiąta jedenasta dwunasta trzynasta czternasta piętnasta szesnasta siedemnasta osiemnasta dziewiętnasta dwudziesta dwudziesta_pierwsza dwudziesta_druga dwudziesta_trzecia"),
];

/// Hours are feminine where the word for hour is.
const FEMININE_HOURS: [(&str, &str); 5] = [
    ("es", "uno>una veintiuno>veintiuna"),
    ("it", "uno>una ventuno>ventuna"),
    ("pt", "um>uma dois>duas"),
    ("ro", "doi>două doisprezece>douăsprezece"),
    ("el", "ένα>μία τρία>τρεις τέσσερα>τέσσερις"),
];

fn nth(list: &str, i: usize) -> String {
    list.split_whitespace().nth(i).unwrap_or_default().replace('_', " ")
}

/// The form of a counted word that goes with `n`.
fn form<'a>(code: &str, n: u64, forms: &'a str) -> &'a str {
    let forms: Vec<&str> = forms.split('|').collect();
    let (one, ten) = (n % 10, n % 100);
    let teen = (11..20).contains(&ten);
    let i = match (code, forms.len()) {
        ("ro", _) => ((ten == 0 || ten > 19) && n != 0) as usize,
        ("lv", _) => (one != 1 || teen) as usize,
        ("ar", 3) => match (n, ten) {
            (2, _) => 0,
            (_, 3..=10) => 1,
            _ => 2,
        },
        ("sl", _) => match ten {
            1 => 0,
            2 => 1,
            3 | 4 => 2,
            _ => 3,
        },
        ("cs" | "sk", 3) => match n {
            1 => 0,
            2..=4 => 1,
            _ => 2,
        },
        ("pl", 3) if n != 1 && one == 1 => 2,
        ("lt", 3) if one != 0 && !teen => (one != 1) as usize,
        ("lt", 3) => 2,
        (_, 3) if teen => 2,
        (_, 3) => match one {
            1 => 0,
            2..=4 => 1,
            _ => 2,
        },
        _ => (n != 1) as usize,
    };
    forms[i.min(forms.len() - 1)]
}

/// Change the last word as `from>to from>to` says.
fn ending(text: &str, rules: &str) -> String {
    for (from, to) in rules.split_whitespace().filter_map(|r| r.split_once('>')) {
        if let Some(start) = text.strip_suffix(from) {
            if start.is_empty() || start.ends_with([' ', '-']) || matches!(from, "eins" | "kettő") {
                return format!("{start}{to}");
            }
        }
    }
    text.to_string()
}

fn below_hundred(w: &Words, n: u64) -> String {
    let (ten, one) = ((n / 10) as usize, (n % 10) as usize);
    if n < 20 {
        return nth(w.ones, n as usize);
    }
    let tens = nth(w.tens, ten - 2);
    match (w.code, ten, one) {
        ("fr", 8, 0) => return "quatre-vingts".into(),
        ("fr", 7, 1) => return "soixante et onze".into(),
        ("fr", 7 | 9, _) => return format!("{tens}-{}", nth(w.ones, one + 10)),
        ("fr", 2..=6, 1) => return format!("{tens} et un"),
        _ if one == 0 => return tens,
        ("es", 2, _) => {
            return nth(
                "veintiuno veintidós veintitrés veinticuatro veinticinco veintiséis veintisiete veintiocho veintinueve",
                one - 1,
            )
        }
        ("hu", 2, _) => return format!("huszon{}", nth(w.ones, one)),
        ("it", _, 1 | 8) => return format!("{}{}", &tens[..tens.len() - 1], nth(w.ones, one)),
        _ => {}
    }
    let ones = nth(w.ones, one);
    match w.and.strip_prefix('<') {
        Some(and) => {
            let ones = ending(&ones, w.before);
            let and = if w.code == "nl" && ones.ends_with('e') { "ën" } else { and };
            format!("{ones}{and}{tens}")
        }
        None => format!("{tens}{}{ones}", w.and),
    }
}

fn below_thousand(w: &Words, n: u64) -> String {
    let (hundred, rest) = ((n / 100) as usize, n % 100);
    if hundred == 0 {
        return below_hundred(w, rest);
    }
    let hundreds = nth(w.hundreds, hundred - 1);
    match (w.code, hundred, rest) {
        ("es", 1, 0) => return "cien".into(),
        ("pt", 1, 0) => return "cem".into(),
        ("el", 1, 0) => return "εκατό".into(),
        (_, _, 0) => return hundreds,
        _ => {}
    }
    let then = match w.code {
        "bg" if rest <= 20 || rest % 10 == 0 => " и ",
        _ => w.then,
    };
    // "deux cents", but "deux cent trois".
    let hundreds = if w.code == "fr" { ending(&hundreds, w.before) } else { hundreds };
    format!("{hundreds}{then}{}", below_hundred(w, rest))
}

/// Four digits at a time, as in Korean; a leading 1 is not said.
fn korean(n: u64) -> String {
    const DIGITS: [&str; 10] = ["", "일", "이", "삼", "사", "오", "육", "칠", "팔", "구"];
    let mut out = String::new();
    for (i, unit) in [(3, " 억 "), (2, "만 "), (1, "")].map(|(i, u)| (i - 1, u)) {
        let part = n / 10_000u64.pow(i) % 10_000;
        if part == 1 && i == 1 {
            out.push_str("만 ");
        } else if part > 0 {
            for (place, name) in [(1000, "천"), (100, "백"), (10, "십"), (1, "")] {
                let d = (part / place % 10) as usize;
                if d > 0 {
                    out.push_str(if d == 1 && place > 1 { "" } else { DIGITS[d] });
                    out.push_str(name);
                }
            }
            out.push_str(unit);
        }
    }
    out.trim().to_string()
}

/// Korean's own numbers, for hours and for counting people and things.
fn korean_own(n: u64) -> String {
    let tens = ["", "열", "스물", "서른", "마흔", "쉰", "예순", "일흔", "여든", "아흔"][(n / 10 % 10) as usize];
    let ones = ["", "한", "두", "세", "네", "다섯", "여섯", "일곱", "여덟", "아홉"][(n % 10) as usize];
    if n == 20 {
        "스무".into()
    } else {
        format!("{tens}{ones}")
    }
}

fn hindi(n: u64) -> String {
    let mut out = Vec::new();
    let mut rest = n;
    for (size, name) in [(10_000_000, "करोड़"), (100_000, "लाख"), (1000, "हज़ार"), (100, "सौ")]
    {
        if rest >= size {
            out.push(format!("{} {name}", hindi(rest / size)));
            rest %= size;
        }
    }
    if rest > 0 || n == 0 {
        out.push(nth(HINDI, rest as usize));
    }
    out.join(" ")
}

fn cardinal(w: &Words, n: u64) -> String {
    match w.code {
        "ko" if n == 0 => return "영".into(),
        "ko" => return korean(n),
        "hi" => return hindi(n),
        _ => {}
    }
    let mut out = String::new();
    let mut rest = n;
    // Spanish counts thousands of millions.
    let first = if w.code == "es" { 1 } else { 2 };
    for i in (0..=first).rev() {
        let size = 1000u64.pow(i as u32 + 1);
        let (count, left) = (rest / size, rest % size);
        if count == 0 {
            continue;
        }
        if !out.is_empty() {
            out.push_str(if w.code == "ar" { " و" } else { " " });
        }
        let (single, forms) = w.scales[i].split_once(';').unwrap_or_default();
        if count == 1 {
            out.push_str(single);
        } else {
            let glued = forms.starts_with('+');
            let mut number = ending(&cardinal(w, count), w.before);
            if forms.starts_with('*') {
                number = ending(&number, w.feminine).replace("κόσια", "κόσιες");
            }
            let forms = forms.trim_start_matches(['+', '*']);
            if w.code == "ar" && count == 2 {
                number.clear();
            }
            let gap = if glued || number.is_empty() { "" } else { " " };
            out.push_str(&format!("{number}{gap}{}", form(w.code, count, forms)));
        }
        rest = left;
        if rest > 0 && i == 0 {
            // What comes between the thousands and the rest.
            let small = rest < 100 || rest % 100 == 0;
            out.push_str(match w.code {
                "pt" if small => " e ",
                "bg" if rest <= 20 || rest % 100 == 0 || (rest < 100 && rest % 10 == 0) => " и ",
                "da" if rest < 100 => " og ",
                "ar" => " و",
                "de" | "it" | "hu" => "",
                _ => " ",
            });
            out.push_str(&below_thousand(w, rest));
            return out;
        }
    }
    if rest > 0 || n == 0 {
        if !out.is_empty() {
            out.push_str(if w.code == "ar" { " و" } else { " " });
        }
        out.push_str(&below_thousand(w, rest));
    }
    out
}

/// A number that may be a year.
fn year(w: &Words, n: u64) -> Option<String> {
    let (first, last) = (n / 100, n % 100);
    let old = (1100..2000).contains(&n);
    match w.code {
        "en" if old || (2010..2100).contains(&n) => Some(match last {
            0 => format!("{} hundred", below_hundred(w, first)),
            1..=9 => format!("{} oh {}", below_hundred(w, first), below_hundred(w, last)),
            _ => format!("{} {}", below_hundred(w, first), below_hundred(w, last)),
        }),
        "hi" if old => Some(format!("{} सौ {}", hindi(first), if last > 0 { hindi(last) } else { String::new() })),
        "de" | "nl" | "sv" | "da" if old => {
            let hundred = match w.code {
                "de" => "hundert",
                "nl" => "honderd",
                "sv" => "hundra",
                _ => " hundrede og ",
            };
            let last = if last > 0 { below_hundred(w, last) } else { String::new() };
            Some(format!("{}{hundred}{last}", below_hundred(w, first)).trim_end_matches(" og ").to_string())
        }
        _ => None,
    }
}

fn digits(w: &Words, text: &str) -> String {
    let one =
        |c: char| c.to_digit(10).map(|d| if w.code == "ko" && d == 0 { "공".into() } else { cardinal(w, d.into()) });
    text.chars().filter_map(one).collect::<Vec<_>>().join(" ")
}

/// A number as it is written, and it as a whole number if it is one.
fn number(w: &Words, text: &str) -> (String, Option<u64>) {
    let point = if matches!(w.code, "en" | "ko" | "hi" | "ar") { '.' } else { ',' };
    let other = if point == '.' { ',' } else { '.' };
    let groups = |mark: char| {
        let mut parts = text.split(mark);
        let first = parts.next().unwrap_or_default().trim();
        text.contains(mark) && (1..=3).contains(&first.len()) && !first.starts_with('0') && parts.all(|p| p.len() == 3)
    };
    let mut plain = text.to_string();
    if groups(other) || text.contains(other) && text.contains(point) {
        plain.retain(|c| c != other);
    }
    plain.retain(|c| !c.is_whitespace());
    let marks = plain.matches(['.', ',']).count();
    if marks > 1 || marks == 1 && plain.contains(point) && groups(point) && point == ',' && w.code == "en" {
        // A date or a version.
        let parts = plain.split(['.', ',']).map(|p| number(w, p).0);
        return (parts.collect::<Vec<_>>().join(" "), None);
    }
    if let Some((whole, part)) = plain.split_once(['.', ',']) {
        let one = matches!(w.code, "en" | "ko" | "hi" | "de") || part.starts_with('0') || part.len() > 3;
        let part = if one { digits(w, part) } else { number(w, part).0 };
        let whole = whole.parse().map_or_else(|_| digits(w, whole), |n| cardinal(w, n));
        return (format!("{whole} {} {part}", w.point), None);
    }
    if plain.len() > 12 || plain.len() > 1 && plain.starts_with('0') {
        return (digits(w, &plain), None);
    }
    let n = plain.parse().unwrap_or(0);
    let bare = plain == text;
    (year(w, n).filter(|_| bare).unwrap_or_else(|| cardinal(w, n)), Some(n))
}

fn english_ordinal(w: &Words, n: u64) -> String {
    let text = cardinal(w, n);
    let at = text.rfind([' ', '-']).map_or(0, |i| i + 1);
    let last = match &text[at..] {
        "one" => "first".into(),
        "two" => "second".into(),
        "three" => "third".into(),
        "five" => "fifth".into(),
        "eight" => "eighth".into(),
        "nine" => "ninth".into(),
        "twelve" => "twelfth".into(),
        t => t.strip_suffix('y').map_or(format!("{t}th"), |t| format!("{t}ieth")),
    };
    format!("{}{last}", &text[..at])
}

fn german_ordinal(w: &Words, n: u64) -> String {
    match n {
        1 => "erste".into(),
        3 => "dritte".into(),
        7 => "siebte".into(),
        8 => "achte".into(),
        n if n < 20 => format!("{}te", cardinal(w, n)),
        n => format!("{}ste", cardinal(w, n)),
    }
}

fn regex(text: &str) -> Regex {
    Regex::new(text).expect("the pattern is right")
}

const MONTHS: &str = "Januar|Jänner|Februar|März|April|Mai|Juni|Juli|August|September|Oktober|November|Dezember";
static TIME: LazyLock<Regex> = LazyLock::new(|| {
    regex(
        r"\b([01]?\d|2[0-3])(?::|\s?[hH]\s?|\.)([0-5]\d)\b(?P<after>\s?(?:Uhr|uur|h|óra|시|часа|sati|hodin|hodín)\b)?",
    )
});
static MONEY: LazyLock<Regex> = LazyLock::new(|| regex(r"([$€])\s?(\d(?:[\d.,]*\d)?)|(\d(?:[\d.,]*\d)?)\s?([$€])"));
static PERCENT: LazyLock<Regex> = LazyLock::new(|| regex(r"%\s?(\d(?:[\d.,]*\d)?)|(\d(?:[\d.,]*\d)?)\s?%"));
static NUMBER: LazyLock<Regex> =
    LazyLock::new(|| regex(r"\d{1,3}(?:[\u{a0}\u{202f}]\d{3})+(?:,\d+)?\b|\d(?:[\d.,]*\d)?"));
/// Where thousands are set apart by a space.
static SPACED: LazyLock<Regex> =
    LazyLock::new(|| regex(r"\b[1-9]\d{0,2}(?:[ \u{a0}\u{202f}]\d{3})+(?:,\d+)?\b|\d(?:[\d.,]*\d)?"));
static ENGLISH: LazyLock<Regex> = LazyLock::new(|| regex(r"\b(\d{1,9})(?:st|nd|rd|th)\b"));
static GERMAN: LazyLock<Regex> = LazyLock::new(|| regex(&format!(r"(?i)\b(der |die |das )?(\d\d?)\. ?({MONTHS})\b")));
/// Things that Korean counts with its own numbers.
static KOREAN: LazyLock<Regex> = LazyLock::new(|| regex(r"\b(\d\d?)\s?(시간|시|개|명|살|마리|잔|병|권|장|송이)"));
static MINUS: LazyLock<Regex> = LazyLock::new(|| regex(r"(^|[\s(])[-−](\d)"));

/// Replace digits by words.
pub fn spell(text: &str, code: &str) -> String {
    let Some(w) = WORDS.iter().find(|w| w.code == code) else {
        return text.replace(['%', '％'], "パーセント");
    };
    // Digits of other scripts.
    let digit = |c: char| match c {
        '٠'..='٩' => char::from(b'0' + (c as u32 - '٠' as u32) as u8),
        '۰'..='۹' => char::from(b'0' + (c as u32 - '۰' as u32) as u8),
        '०'..='९' => char::from(b'0' + (c as u32 - '०' as u32) as u8),
        '٪' => '%',
        c => c,
    };
    let mut text: String = text.chars().map(digit).collect();
    if !text.contains(|c: char| c.is_ascii_digit()) {
        return text;
    }
    text = MINUS.replace_all(&text, |c: &regex::Captures| format!("{}{} {}", &c[1], w.minus, &c[2])).into_owned();
    text = TIME
        .replace_all(&text, |c: &regex::Captures| {
            let whole = c[0].to_string();
            // 9.30 is a time only where a word says so.
            let mark = &whole[c[1].len()..whole.len() - c.name("after").map_or(0, |m| m.len()) - 2];
            if mark == "." && c.name("after").is_none() || mark.contains(['h', 'H']) && code != "fr" {
                return whole;
            }
            let (h, m): (u64, u64) = (c[1].parse().unwrap_or(0), c[2].parse().unwrap_or(0));
            let hour = match HOURS.iter().find(|x| x.0 == code) {
                Some(x) => nth(x.1, if code == "ar" { h as usize % 12 } else { h as usize }),
                None if code == "ko" && h > 0 => korean_own(if h > 12 { h - 12 } else { h }),
                None if code == "fr" && h == 1 => "une".into(),
                None if code == "de" => ending(&cardinal(w, h), w.before),
                None => {
                    let rules = FEMININE_HOURS.iter().find(|x| x.0 == code).map_or("", |x| x.1);
                    ending(&cardinal(w, h), rules)
                }
            };
            // Nine and thirty would be 39.
            if let ("ar", Some(part)) = (code, [(15, "والربع"), (30, "والنصف")].iter().find(|p| p.0 == m)) {
                return format!("{hour} {}", part.1);
            }
            let minute = match (code, m) {
                ("en", 1..=9) => format!("oh {}", cardinal(w, m)),
                _ => cardinal(w, m),
            };
            let said = w.clock[(m > 0) as usize].replace("{h}", &hour).replace("{m}", &minute);
            if code == "fr" && h < 2 {
                said.replace("heures", "heure")
            } else {
                said
            }
        })
        .into_owned();
    text = MONEY
        .replace_all(&text, |c: &regex::Captures| {
            let get = |i: usize| c.get(i).map(|m| m.as_str());
            let sign = get(1).or(get(4)).unwrap_or_default();
            let (said, n) = number(w, get(2).or(get(3)).unwrap_or_default());
            let said = if n == Some(1) { ending(&said, w.before) } else { said };
            format!("{said} {}", form(code, n.unwrap_or(2), if sign == "$" { w.dollar } else { w.euro }))
        })
        .into_owned();
    text = PERCENT
        .replace_all(&text, |c: &regex::Captures| {
            let (said, n) = number(w, c.get(1).or(c.get(2)).map_or("", |m| m.as_str()));
            match code {
                "tr" => format!("{} {said}", w.percent),
                _ => format!("{said} {}", form(code, n.unwrap_or(2), w.percent)),
            }
        })
        .into_owned();
    match code {
        "en" => {
            text = ENGLISH
                .replace_all(&text, |c: &regex::Captures| english_ordinal(w, c[1].parse().unwrap_or(0)))
                .into_owned()
        }
        "de" => {
            text = GERMAN
                .replace_all(&text, |c: &regex::Captures| {
                    let article = c.get(1).map_or("", |m| m.as_str());
                    let n = if article.is_empty() { "n" } else { "" };
                    format!("{article}{}{n} {}", german_ordinal(w, c[2].parse().unwrap_or(0)), &c[3])
                })
                .into_owned()
        }
        "ko" => {
            text = KOREAN
                .replace_all(&text, |c: &regex::Captures| match c[1].parse().unwrap_or(0) {
                    0 => c[0].to_string(),
                    n => format!("{} {}", korean_own(n), &c[2]),
                })
                .into_owned();
        }
        _ => {}
    }
    let mut out = String::with_capacity(text.len() * 2);
    let mut at = 0;
    let spaced =
        matches!(code, "fr" | "ru" | "uk" | "pl" | "cs" | "sk" | "bg" | "hu" | "fi" | "et" | "lt" | "lv" | "sv");
    for m in if spaced { &SPACED } else { &NUMBER }.find_iter(&text) {
        out.push_str(&text[at..m.start()]);
        // Koreans write what is counted right behind the number.
        let apart = |c: char| c.is_alphabetic() && code != "ko";
        if out.ends_with(apart) {
            out.push(' ');
        }
        if out.ends_with('-') && text[..m.start() - 1].ends_with(|c: char| c.is_ascii_digit()) {
            out.pop();
            out.push_str(if code == "en" { " to " } else { " - " });
        }
        out.push_str(&number(w, m.as_str()).0);
        at = m.end();
        let mut next = text[at..].chars();
        match (next.next(), next.next(), next.next()) {
            // "14. března": the full stop only says that it is the 14th.
            (Some('.'), Some(' '), Some(c)) if c.is_lowercase() => at += 1,
            (Some(c), ..) if apart(c) => out.push(' '),
            _ => {}
        }
    }
    out.push_str(&text[at..]);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbers_in_words() {
        let mut wrong = Vec::new();
        for (code, text, words) in [
            ("en", "348", "three hundred forty-eight"),
            ("en", "In 1990, 2,500 people", "In nineteen ninety, two thousand five hundred people"),
            ("en", "3.05", "three point zero five"),
            ("en", "the 21st of 10-15", "the twenty-first of ten to fifteen"),
            ("en", "at 9:30 or 9:05", "at nine thirty or nine oh five"),
            ("en", "$1 and €20", "one dollar and twenty euros"),
            ("en", "MP3 at -5", "MP three at minus five"),
            ("de", "1990", "neunzehnhundertneunzig"),
            ("de", "2021", "zweitausendeinundzwanzig"),
            ("de", "am 14. März um 9:30 Uhr", "am vierzehnten März um neun Uhr dreißig"),
            ("de", "1.250,5", "eintausendzweihundertfünfzig Komma fünf"),
            ("fr", "71, 80, 91, 200, 203, 1990", "soixante et onze, quatre-vingts, quatre-vingt-onze, deux cents, deux cent trois, mille neuf cent quatre-vingt-dix"),
            ("fr", "à 9h30", "à neuf heures trente"),
            ("es", "25 100 348", "veinticinco cien trescientos cuarenta y ocho"),
            ("es", "21.000", "veintiún mil"),
            ("pt", "348 1990 2100", "trezentos e quarenta e oito mil novecentos e noventa dois mil e cem"),
            ("it", "28 348 2000", "ventotto trecentoquarantotto duemila"),
            ("nl", "22 348", "tweeëntwintig driehonderd achtenveertig"),
            ("da", "25 1990", "fem og tyve nitten hundrede og halvfems"),
            ("sv", "348", "trehundrafyrtioåtta"),
            ("ro", "2000 25000", "două mii douăzeci și cinci de mii"),
            ("ru", "2000 5000 21%", "две тысячи пять тысяч двадцать один процент"),
            ("uk", "348", "триста сорок вісім"),
            ("pl", "o 9:30, 22 000", "o dziewiąta trzydzieści, dwadzieścia dwa tysiące"),
            ("cs", "14. března", "čtrnáct března"),
            ("sl", "25", "petindvajset"),
            ("bg", "1990 348", "хиляда деветстотин и деветдесет триста четиридесет и осем"),
            ("el", "3000", "τρεις χιλιάδες"),
            ("fi", "348 2000", "kolmesataaneljäkymmentäkahdeksan kaksituhatta"),
            ("hu", "25 2000", "huszonöt kétezer"),
            ("tr", "%25", "yüzde yirmi beş"),
            ("id", "1990", "seribu sembilan ratus sembilan puluh"),
            ("ko", "9시 30분 1990년 25명", "아홉 시 삼십분 천구백구십년 스물다섯 명"),
            ("ko", "3월 14일", "삼월 십사일"),
            ("hi", "348 1990", "तीन सौ अड़तालीस उन्नीस सौ नब्बे"),
            ("ar", "9:30 9:40", "التاسعة والنصف التاسعة وأربعون دقيقة"),
            ("el", "3:15", "τρεις και δεκαπέντε"),
            ("pt", "2:15", "duas e quinze"),
            ("ar", "348", "ثلاثمئة وثمانية وأربعون"),
            ("ar", "١٩٩٠", "ألف وتسعمئة وتسعون"),
            ("ja", "9時30分", "9時30分"),
            ("en", "0123", "zero one two three"),
        ] {
            let said = spell(text, code);
            if said != words {
                wrong.push(format!("{code} {text}: {said}"));
            }
        }
        assert!(wrong.is_empty(), "{wrong:#?}");
    }

    #[test]
    fn every_language_has_all_numbers() {
        for w in WORDS {
            for n in (0..1200).chain([9999, 10_000, 10_001, 123_456, 1_000_000, 987_654_321, 999_999_999_999]) {
                let said = cardinal(w, n);
                let bad = said.trim() != said || said.contains("  ") || said.contains(['_', '|', '+', '*', ';']);
                assert!(
                    !said.is_empty() && !bad && !said.contains(|c: char| c.is_ascii_digit()),
                    "{} {n} {said}",
                    w.code
                );
            }
            if !matches!(w.code, "hi" | "ko") {
                let counts = [w.ones, w.tens, w.hundreds].map(|l| l.split_whitespace().count());
                assert_eq!(counts, [20, 8, 9], "{}", w.code);
            }
        }
        assert_eq!(HINDI.split_whitespace().count(), 100);
        let all = crate::langs::LANGUAGES.iter().filter(|l| **l != "ja");
        assert!(all.clone().all(|l| WORDS.iter().any(|w| w.code == *l)) && all.count() == WORDS.len());
    }
}
