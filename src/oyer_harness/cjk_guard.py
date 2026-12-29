"""Conservative prose checks and byte-level BPE suppression. No model dependencies."""
import json
import re
from pathlib import Path

# Single-character Simplified → Traditional changes, excluding characters
# representable in KS X 1001 or Big5. Freeze the set across OS releases.
_SIMPLIFIED = frozenset(
    '㑇㑩㓥㔉㖊㖞㘎㟆㤘㧐㧑㧟㨫㭎㱩㱮㲿㶉㶶㶽㺍䁖䃅䅉䅟䇲䌶䌷䌸䌹䌺䌼䌽䌾䍀䍁䏝䓕䓖䓨䗖䙓䜣䜧䜩䝙䞍䞐䥽䦃䩄䯄䯅䲝䲟䲠䲢䴓䴔䴕䴖䴗䴘䴙䶮专业丛'
    '东丝丢两严丧个临为丽举义乌乐乔习乡书买乱争亏亚产亩亲亵亸亿仅从仑仓仪们众会伛伞伟传伣伤伥伦伧伪伫佥侠侣侥侦侧侨侩侪侬俣俦俨俩俪俫俭债倾偬'
    '偻偾偿傥傧储傩兑兖兰关兴兹养兽冁内冈册写军农冯冲决况冻净减凑凛凤凫凭凯击凿刍刘则刚创删别刬刭刽刿剀剂剐剑剥剧劝办务劢动励劲劳势勋勚匀匦匮'
    '区医华协单卖卢卤卧卫厅历厉压厌厍厐厕厢厣厨厩厮县叁参叆叇双发变叙叠叶号叹叽吓吕吗吣启吴呐呒呓呕呖呗员呙呛呜咏咙咛咝响哑哒哓哔哕哗哙哜哝哟'
    '唛唝唠唡唢唤啧啬啭啮啰啴啸喷喽喾嗫嗳嘘嘤嘱噜嚣团园囱围囵国图圆圹场块坚坛坜坝坞坟坠垄垅垆垒垦垩垫垭垯垱垲垴埘埙埚埯堑堕塆墙壮声壳壶壸处备'
    '够头夹夺奁奂奋奖奥妆妇妈妩妪妫姗姹娄娅娆娇娈娱娲娴婳婴婵婶媪媭嫒嫔嫱嬷孙学孪宝实宠审宪宫宽宾寝对寻导寿将尔尘尝尧尴尽层屃屉届属屡屦屿岁岂'
    '岖岗岘岙岚岛岽岿峃峄峡峣峤峥峦崂崃崄崭嵘嵚嵝巅巩巯币帅师帏帐帜带帧帮帱帻帼幂广庆庐庑库应庙庞废庼廪开弃张弥弪弯弹归当录彟彻径徕忆忧忾态怂'
    '怃怄怅怆总怼怿恋恳恶恸恹恺恻恼恽悦悫悬悭悮悯惧惨惩惫惬惭惮惯愠愤愦慑慭懑懒懔戆戋戏戗战戬戯户执扩扪扫扬抚抟抠抡抢护报担拟拢拣拥拦拧拨择挚'
    '挛挜挝挞挟挠挡挢挣挤挥挦捝捞损捡换捣掳掴掷掸掺掼揽揾揿搀搁搂搅摄摅摆摇摈摊撄撵撷撸撺擞攒敌敛敩数斋斓斩断旧时旷旸昙昼昽显晓晔晕晖暂暧术杀'
    '杂权条来杨杩枞枢枣枥枧枨枪枫枭柠柽栀栅标栈栉栊栋栌栎栏树样栾桠桡桢档桤桥桦桧桨桩梦梼梾梿检棁棂椁椟椠椤椭楼榄榅榇榈榉槚槛槟槠横樯樱橥橱橹'
    '橼檩欢欤欧歼殁殇残殒殓殚殡殴毂毕毙毡毵氇氢氩氲汇汉汤汹沟没沣沤沥沦沧沨沩沪泪泶泷泸泺泻泼泽泾浃浅浆浇浈浉浊测浍济浏浐浑浒浓浔浕涛涝涞涟涠'
    '涡涢涣涤润涧涨涩渊渌渍渎渐渑渔渖温湾湿溁溃溅溆溇滗滚滞滟滠满滢滤滥滦滨滩滪漤潆潇潋潍潜潴澛澜濑濒灏灭灯灵灾灿炀炉炜炝炼炽烁烂烃烛烦烧烨烩'
    '烫烬热焕焖焘煴爱爷牍牦牵牺犊状犷犸犹狈狝狞独狭狮狯狰狱狲猃猎猕猡猬献獭玑玙玚玛玮环现玱玺珐珑珰珲琎琏琐琼瑶瑷璎瓒瓯电画畅畴疖疗疟疠疡疬疭'
    '疮疯疴痈痉痖痨痪痫瘅瘆瘗瘘瘪瘫瘾瘿癞癣癫皑皱皲盏盐监盗盘眍眦眬睁睐睑瞆瞒瞩矫矶矾矿砀码砖砗砚砜砺砻砾础硁硕硖硗硙硚硷碛碜碱礴礼祃祎祢祯祷'
    '祸禀禄禅秃秆积称秽秾稆税稣稳穑穷窃窍窎窑窜窝窥窦窭竖竞笃笋笔笕笺笼笾筚筛筜筝筹筼签简箓箦箧箨箩箪箫篑篓篮篯簖籁籴类籼粜粝粤粪糁糇紧絷纟纠'
    '纡红纣纤纥约级纨纩纪纫纬纭纮纯纰纱纲纳纴纵纶纷纸纹纺纻纼纽纾线绀绁绂练组绅细织终绉绊绋绌绍绎经绐绑绒结绔绕绖绗绘给绚绛络绝绞统绠绡绢绣绤'
    '绥绦继绨绩绪绫绬续绮绯绰绱绲绳维绵绶绷绸绹绺绻综绽绾绿缀缁缂缃缄缅缆缇缈缉缊缋缌缍缎缏缐缑缒缓缔缕编缗缘缙缚缛缜缝缞缟缠缡缢缣缤缥缦缧缨'
    '缩缪缫缬缭缮缯缰缱缲缳缴缵罂罗罚罢罴羁羟翘翙翚耢耧耸耻聂聋职聍联聩聪肃肠肤肾肿胀胁胆胧胨胪胫胶脉脍脏脐脑脓脔脱脶脸腘腭腻腽腾膑臜舆舣舰舱'
    '舻艰艳艺节芈芗芜苁苇苈苋苌苍苎苏茎茏茑茔茕荆荙荚荛荜荞荟荠荡荣荤荥荦荧荨荩荪荫荬荭荮药莅莱莲莳莴莶获莸莹莺莼萚萝萤营萦萧萨葱蒇蒉蒋蒌蓝蓟'
    '蓠蓣蓥蓦蔷蔹蔺蔼蕰蕲蕴薮藓虏虑虚虬虽虾虿蚀蚁蚂蚬蛊蛎蛏蛮蛰蛱蛲蛳蛴蜕蜗蝇蝈蝉蝼蝾螀螨蟏衅衔补衬衮袄袅袆袜袭袯装裆裈裢裣裤裥褛褴襕见观觃规'
    '觅视觇览觉觊觋觌觍觎觏觐觑觞觯訚詟誉誊讠计订讣认讥讦讧讨让讪讫讬训议讯记讱讲讳讴讵讶讷许讹论讻讼讽设访诀证诂诃评诅识诇诈诉诊诋诌词诎诏诐'
    '译诒诓诔试诖诗诘诙诚诛诜话诞诟诠诡询诣诤该详诧诨诩诪诫诬语诮误诰诱诲诳说诵诶请诸诹诺读诼诽课诿谀谁谂调谄谅谆谇谈谊谋谌谍谎谏谐谑谒谓谔谕'
    '谖谗谘谙谚谛谜谝谞谟谠谡谢谣谤谥谦谧谨谩谪谫谬谭谮谯谰谱谲谳谴谵谶豮贝贞负贠贡财责贤败账货质贩贪贫贬购贮贯贰贱贲贳贴贵贶贷贸费贺贻贼贽贾'
    '贿赀赁赂赃资赅赆赇赈赉赊赋赌赍赎赏赐赑赒赓赔赕赖赗赘赙赚赛赜赝赞赟赠赡赢赣赪赵趋趱趸跃跄跞践跶跷跸跹跻踌踬踯蹑蹒蹰蹿躏躜躯车轧轨轩轪轫转'
    '轭轮软轰轱轲轳轴轵轶轷轸轹轺轻轼载轾轿辀辁辂较辄辅辆辇辈辉辊辋辌辍辎辏辐辑辒输辔辕辖辗辘辙辚辞辩辫边辽达迁过迈运还这进远违连迟迩迳选逊递'
    '逦逻遗遥邓邝邬邮邹邺邻郏郐郑郓郦郧郸酂酝酦酱酽酾酿释鉴銮錾钅钆钇针钉钊钋钌钍钎钏钐钑钒钓钔钕钖钗钘钙钚钛钜钝钞钟钠钡钢钣钤钥钦钧钨钩钪钫'
    '钬钭钮钯钰钱钲钳钴钵钶钷钸钹钺钻钼钽钾钿铀铁铂铃铄铅铆铇铈铉铊铋铌铍铎铏铐铑铒铓铔铕铖铗铘铙铚铛铜铝铞铟铠铡铢铣铤铥铦铧铨铩铪铫铬铭铮铯'
    '铰铱铲铳铴铵银铷铸铹铺铻铼铽链铿销锁锂锃锄锅锆锇锈锉锊锋锌锍锎锏锐锑锒锓锔锕锖锗锘错锚锛锜锝锞锟锠锡锢锣锤锥锦锧锨锩锪锫锬锭键锯锰锱锲锳'
    '锴锵锶锷锸锹锺锻锼锽锾锿镀镁镂镃镄镅镆镇镈镉镊镋镌镍镎镏镐镑镒镓镔镕镖镗镘镙镚镛镜镝镞镟镠镡镢镣镤镥镦镧镨镩镪镫镬镭镮镯镰镱镲镳镴镵镶长'
    '门闩闪闫闬闭问闯闰闱闲闳间闵闶闷闸闹闺闻闼闽闾闿阀阁阂阃阄阅阆阇阈阉阊阋阌阍阎阏阐阑阒阓阔阕阖阗阘阙阚阛队阳阴阵阶际陆陇陈陉陕陧陨险随隐'
    '隶隽难雏雠雳雾霁霡霭靓静靥鞑鞒鞯韦韧韨韩韪韫韬韵页顶顷顸项顺须顼顽顾顿颀颁颂颃预颅领颇颈颉颊颋颌颍颎颏颐频颒颓颔颕颖颗题颙颚颛颜额颞颟颠'
    '颡颢颤颥颦颧风飏飐飑飒飓飔飕飖飗飘飙飚飞飨餍饣饤饥饦饧饨饩饪饫饬饭饮饯饰饱饲饳饴饵饶饷饸饹饺饻饼饽饾饿馀馁馂馃馄馅馆馇馈馉馊馋馌馍馎馏馐'
    '馑馒馓馔馕马驭驮驯驰驱驲驳驴驵驶驷驸驹驺驻驼驽驾驿骀骁骂骃骄骅骆骇骈骉骊骋验骍骎骏骐骑骒骓骔骕骖骗骘骙骚骛骜骝骞骟骠骡骢骣骤骥骦骧髅髋髌'
    '鬓鬶魇魉鱼鱽鱾鱿鲀鲁鲂鲃鲄鲅鲆鲇鲈鲉鲊鲋鲌鲍鲎鲏鲐鲑鲒鲓鲔鲕鲖鲗鲘鲙鲚鲛鲜鲝鲞鲟鲠鲡鲢鲣鲤鲥鲦鲧鲨鲩鲪鲫鲬鲭鲮鲯鲰鲱鲲鲳鲴鲵鲶鲷鲸鲹鲺鲻'
    '鲼鲽鲾鲿鳀鳁鳂鳃鳄鳅鳆鳇鳈鳉鳊鳋鳌鳍鳎鳏鳐鳑鳒鳓鳔鳕鳖鳗鳘鳙鳚鳛鳜鳝鳞鳟鳠鳡鳢鳣鳤鸟鸠鸡鸢鸣鸤鸥鸦鸧鸨鸩鸪鸫鸬鸭鸮鸯鸰鸱鸲鸳鸴鸵鸶鸷鸸鸹'
    '鸺鸻鸼鸽鸾鸿鹀鹁鹂鹃鹄鹅鹆鹇鹈鹉鹊鹋鹌鹍鹎鹏鹐鹑鹒鹓鹔鹕鹖鹗鹘鹙鹚鹛鹜鹝鹞鹟鹠鹡鹢鹣鹤鹥鹦鹧鹨鹩鹪鹫鹬鹭鹮鹯鹰鹱鹲鹳鹴鹾麦麸麹黄黉黡黩黪'
    '黾鼋鼍鼗鼹齐齑齿龀龁龂龃龄龅龆龇龈龉龊龋龌龙龚龛龟鿎鿏鿔鿭'
)
_PHRASES = """因此 但是 虽然 因为 并且 根据 没有 不是 可以 应该 问题 用户 于此 先后 其与 反之
关于 对于 进行 我们 他们 什么 怎么 已经 无法 其实 比如 这是 这个 那么 如果 然后 还是
认为 以及 通过 对应 这样 这种 这些 一个 作为 存在于 例如说 也就 就是 也许 为什么""".split()
# 不能 is also a Korean legal term. Require evidence of a Mandarin context.
_LEAK = re.compile("|".join(sorted(_PHRASES, key=len, reverse=True))
                   + r"|不能(?=[够说将把在让]|直接|认为)|[\u3040-\u30fa\u30fd-\u30ff"
                   + "".join(sorted(_SIMPLIFIED)) + "]")
_PROTECTED = re.compile(r"[\u1100-\u11ff\u3130-\u318f\ua960-\ua97f\uac00-\ud7ff\uffa0-\uffdc"
                        r"\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\U00020000-\U000323af]")


def detect_cjk_leaks(text: str) -> list[str]:
    """Return occurrences in order, counting repeated leaks separately."""
    return _LEAK.findall(text)


def split_cjk_leaks(text: str) -> list[str]:
    """Return untouched fragments, including empty ones at the boundaries."""
    return _LEAK.split(text)


def _byte_decoder():
    visible = set(range(33, 127)) | set(range(161, 173)) | set(range(174, 256))
    return {chr(i): i for i in visible} | {
        chr(256 + n): i for n, i in enumerate(sorted(set(range(256)) - visible))
    }


_BYTES = _byte_decoder()


def _decode(token):
    try:
        return bytes(_BYTES[c] for c in token).decode("utf-8")
    except KeyError:
        return token  # plain Unicode
    except UnicodeDecodeError:
        return ""  # split UTF-8 bytes carry no safe character identity


def _target(text):
    hit = False
    for char in text:
        if "\u3040" <= char <= "\u30ff" or char in _SIMPLIFIED:
            hit = True
        elif _PROTECTED.match(char):
            return False  # protect even mixed tokens containing Hangul or other Han
    return hit


def build_logit_bias_from_tokenizer(tokenizer_json_path, *, bias=-100.0, max_entries=None) -> dict[str, float]:
    """Build a deterministic token-ID map from a local Hugging Face BPE vocabulary."""
    if type(bias) not in (float, int) or not -100 <= bias <= 0:
        raise ValueError("bias must be between -100 and 0")
    if max_entries is not None and (type(max_entries) is not int or max_entries < 0):
        raise ValueError("max_entries must be a nonnegative integer")
    data = json.loads(Path(tokenizer_json_path).read_text(encoding="utf-8"))
    vocab = data["model"]["vocab"]
    special = {item["id"] for item in data.get("added_tokens", []) if item.get("special")}
    ids, seen = set(), set()
    for token, number in vocab.items():
        if type(number) is not int or number < 0:
            raise ValueError("invalid token ID")
        if number in seen:
            raise ValueError("duplicate token ID")
        seen.add(number)
        if number not in special and _target(_decode(token)):
            ids.add(number)
    return {str(i): float(bias) for i in sorted(ids)[:max_entries]}


def load_bias(path):
    values = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(values, dict) or not all(
        re.fullmatch(r"0|[1-9][0-9]*", key) and type(v) in (int, float) and -100 <= v <= 0
        for key, v in values.items()
    ):
        raise ValueError("expected a token ID to nonpositive logit bias JSON object")
    return values
