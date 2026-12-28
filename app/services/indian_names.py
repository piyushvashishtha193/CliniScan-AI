"""
Common Indian names and cities, for masking names that spaCy's English model misses: most of them in Hinglish, and nearly all in
lower-case text (Whisper's Devanagari output has no capital letters after conversion).

Names are compared by sound, so "Pooja" also finds "puja" and "raajesh" finds "Rajesh". A name that isn't listed can still
be caught by spaCy or by the phrases in redaction.py ("mera naam X hai", "Dr. X", "X ji").

Part of the list comes from Faker (en_IN and hi_IN), MIT licence, Copyright (c) 2012 Daniele Faraglia.
"""

import re

NAMES = """
ramlal lopamudra thirumalai maithyu davinder kamat kaamat venugopal chattopadhyay satvik ayyangar barua devashri mohanti ayana idris uddin tangkhul
sodhi azhar sunaina
aabha aadhya aadity aahana aahuja aakaanksha aakash aananda aarav aarini aarna aarnav aarush aarya aashi aayush abbas abdul abeer abhay
abhijit abhilaasha abhimanyu abhinav abhiram abhishek abidi acharya adil aditi aditya advaith advay advik advika adweta adya afzal agarvaal
agastya agate agrawal ahluvaaliya ahluwalia ahmad ahmed aisha aishani aishvarya ajay ajit akbar akhil akhilesh akhtar akram akshay alam
alexander ali alka almeida alok amaira aman amanpreet amara amarjeet amble amina amir amit amita amitabh amla amol amrita amruta anamika
anandi ananya anay anbu andra andrew anika aniket anil anila anima aniruddh anish anita anjali anjana anju ankit ankita annapurna ansari
ansh anshu anshul anthony antony anu anuj anuja anupama anuradha anurag anusha anushka anvi anwar anya ao aparna apte apurva aradhana
archana arif arin arjun arora arpit arpita arun aruna arundhati arunima arvind aryan ashish ashok ashwin ashwini asif asim aslam atharv atul
atwal avanti avinash avni avtar ayaan ayesha ayyar azaan azhar babita baburao bachchan bachittar badami baghyawati bahadurjit bahl bains
bajaj bajwa bakhshi bakshi balaasubramaaniyam balaji balakrishnan balasubramanian balay baldev balendra balhaar baljeet baljiwan balraam
balveer balvindar balwant balwinder banarji banerjee banik banjeet bano bansal barad baral baria baruah basak bassi basu batra bava bedi
begam begum behl benjamin bhagat bhakta bhalla bhandari bhanu bhanumati bharadvaaj bhardwaj bhargav bhargava bhasin bhaskar bhaskaran bhat
bhatia bhatnaagar bhattaachaary bhattacharya bhatti bhavani bhavesh bhavika bhavini bhavsar bhavya bhide bhim bhosale bhosle bhowmick
bhupendra bhushan bhutia bilal bimal bimala biplab birendra bishakha bisht biswas bittu boase bobal borah borde borkar bose brahmbhatt brar
brijesh brinda buch bumb buruh butala caleb chaaya chacko chada chadha chahal chaitaly chaitanya chakrabarti chakraborty chakradev
chakradhar chakravarti chakrika champak chanakya chandana chander chandni chandra chandrakaant chandrakaanta chandran chandrashekhar
chandresh charita charles charvi chasmum chatarji chatresh chatterjee chatura chaturvedi chaudhari chaudhary chaudhry chaudhuri chaudry
chauhaan chavan chawla cheema cherian chettri chhabra chishti chodhri chokshi chopra choudhary choudhry choudhury chowdary chowdhury
christopher comar daamodar daasgupta daksh daksha dakshesh dalaja dalal dalbir damini damyanti daniel danish darika darsh darshana datta
dattatray david dayaaraam dayal dayamai dayita deb debashish debbarma deepa deepali deepika deka deol desai deshmukh deshpaande devan
devansh devdaan devdaas devendra devi devika devraaj dey dhaliwal dhananjay dharma dharmendra dhaval dhawan dheeraj dhillon dhingra dhriti
dhruv dilip dimple dinesh dipak dipta dipti disilva disuja divya dixit dnyaneshwar dolly dolma dominic dora doshi dsilva dsouza dube dubey
dugal dugar durga dutt dutta dvivedi dyal edhitha edwin eesha eiravati ekaja ekalinga ekani ekansh ekanta ekantika ekapad ekaraj ekavir
ekbal ekiya eknath elijaabeth elijah enjel esha eshana ethan faisal faizan falan falguni faqid farah faras farhan farida fariq faris farooq
farooqui fatima fernandes fernandez firoz fitan fiyaz frado francis frederick gaavde gaba gabriel gade gadkari gagan gaikwad gandhi ganesan
ganesh ganguly gara garde garg garima gauda gaurang gaurangi gaurav gauri gaurika gautam gautami gavaskar gavin gayathri gayatri geeta
geetanjali geetika george gera ghose ghosh gill girik girindra girish goda goel gogoi gokhale gokul gomes gopaal gopalakrishnan gopinaath
goswami gotam gour gourav govind gowda goyal grewal grover gulati gulnaz gulshan gulzaar gunbir guneet gupta gurjeet gurmeet gurpreet
gurudas gurung haashmi habib hajaarika halder hameed hamsini handa hanif hansda hanumaan harbhajan harendr hariharan harinakshi harini
hariom harish harita harjeet harmeet harpreet harrison harsh harsha harshad harshal harshil harshit harshita hasan hayer hayre hegde hema
hemal hemang hemangini hemani hemant hembram hemlata henry himani himanshu hina hiral hitesh hora hredhaan hritik hussain ibrahim idika
iftikhar ijaya ikbal ikshita imaran imran imtiyaz inaya indali indira indrajeet indu irfan irya isaac isaiah ishaan ishani ishanvi ishita
ishwar ismail iyengar iyer jaavkar jackson jacob jadhav jagan jagannaath jagdish jaggi jagjit jagrati jagtar jagvi jaideep jain jairaj
jaiswal jalsa jamal jamila janaki janani januja janya jasbir jasmeet jason jaspreet jassi jaswant jaswinder jatin javed jayant jayaraman
jayashree jaydev jayendr jayesh jayraaman jeetendra jeremiah jetli jha jhaadav jhaveri jignesh jindal jitendr jitin joel johal john jon
jonathan jose joseph joshi joshua junaid jyotsana jyotsna kaalidaas kaanti kabir kadakia kade kailaash kakar kalita kalpit kalyani kamala
kamath kamboj kamdar kamla kamlesh kamya kanda kanika kannan kapadia kapil kapoor karim karishma karnik karpe karthik kartik kashish kashor
kashori kashvi kashyap kaul kaur kaushal kaushalya kaushik kaveri kavita kavya kazi kazmi kedar keer keshav ketan kevin keya khadija khalid
khanna khanolkar kharkongor khatoon khatri khosla khurana kiaan kibe kirti kishan kishore kohli konda konyak korpal koshy kothari krish
krisha krishn krishna krishnamurthy krishnan kritika kshitij kuldeep kulkarni kulwinder kumaar kumaran kumer kunaal kunda kundu kunti
kuraishi kurian kurup kuruvilla kusum kutty laara laavanya laban ladli lajita lakhan lakhvinder laksh lakshit lakshman lakshmi lalit lalita
lalthanzuala lata latika leela leena lepcha liam libni lilaavti limbu lipika lissy lobo lochan lohit loke lokesh longkumer lopa lubna luke
luthra lyngdoh maadhav maalti maanas maandip madan madhavi madhu madhukar madhuri mahaavir mahadev mahajan mahendra mahesh mahika mahmood
mahra maiti majid majumdaar malhotra malini mallick mamata mammen manbir manda mander mangat mangesh manindr manish manisha manjeet manju
manjula manjunaath manjusha manmohan manoj manpreet mansi mansoor mansuri manvi manya marak mariam mary maryam mathew mathur maurya mayank
mayur medha meena meenakshi meenakshisundaram meera megha meghana meghna mehboob mehra mehta mehul mekhala memon menan mendes menon michael
mihir milind minal minhas mirza mishra misra mistry mital mitali mitesh mitra mitter modi mody mohammad mohammed mohanty mohini mohit mohna
monika monu morar mridula mudit mugdha muhammad mukesh mukherjee mukhopadhyay mukta mukul mukund mumtaz munir munshi murali murji murmu
murthy murty murugan murugesan musa mustafa mutti naaraayan naayar nachiket nadeem nadig nadkarni nafisa nagaraj nagarajan nagesh nageshwar
nagi nagma nagy naidu naik nair naksh nakul nambiar namita namrata nandi nandini nandkishore naqvi narain narang narasimhan narayanan
narendr narendra naresh nargis narula naseem nasir nataasha natarajan nathan nathaniel naveen navjot navneet navya nayak nazareth nazia
nazir neelam neelima neeraj neeru neeta neetu neha netra nicholas niharika nikhil nikhila nikita nilesh nimisha nimrat niranjan nirav nirja
nirmala nisha nishant nishita nitara nitesh nitin noah noorjahan nori nurajhaan nusrat odika oeshi ojas oliver omaja omisha omkaar omprakash
omya onkar onveer oommen oraon orinder oscar osha oviya paandey paarvati paatil padma padmaavti padmanabhan padmavati padmini pallav pallavi
panchal pandya panicker panini pankaj paramjeet parekh paresh parikh parmar parmer parminder parsa parth parul parveen parvez pasha paswan
patel pathak pathan patnaik patrick pavaar pavan pavani pema pereira peri peter phadke pharnaandis philip pillai pillay pingle pinto
pitaambar piyush poonam prabha prabhaakar prabhaat prabodh prachi pradeep pradyumna prajakta prajapati pramila pramod pranav pranay praneel
pranit pranjal prasanna prashad prashant prataap pratyush praveen preeti prema prisha priya priyaank priyanka puneet punita purnima purohit
purushottam pushpa qadim qarin qasim quincy qureshi qushi raadha raahul raaj raajan raajendr raajesh raajiv raakesh raamchandr raamkrishn
raamnaathan raav rachana rachita radhakrishnan radhika rafiq raghav raghavan raghu raghunath raghuvir rahim rahman raja rajagopal
rajagopalan rajani rajat rajata rajendra rajeshri rajeshwari rajkumar rajni rajnikaant rajput raju ramachandran ramakrishnan raman
ramanathan ramaswamy ramesh rameshwar ramnath ramya rana ranbir randhawa randhir rangan ranganathan rangaraajan ranjan ranjana ranjeet
ranjitha ranveer rao rashid rashmi rastogi rathi rathod rathore ratnam ratta raut ravel ravi ravinder ravindra rawat rayaan razia reang
reddi reddy reema reena rege rehaan rehana rehman renu renuka reshma reva revathi reyansh richa riddhi rishabh ritesh ritika riya riyaz
rizvi rizwan robert rodrigues rohan rohini rohit rohna ronith rosy rout roy rubina ruchika rudra rukhsana rukhsar rukmini ruksana rupa
rupali rupesh rupindr rushil ryan saanvi saarika saavitri sabharwal sabina sachar sachdev sachdeva sachi sachin sadia saeed safiya sagarika
saha sahil sahni sahoo sahota saif saikia saini sajid saksena salim salma salman salunkhe salvi sameer samesh sami samina sampath samra
samuel sanaya sandal sandeep sandhu sangeeta sangha sanghvi sangma sanjana sanjay sanjeev sanjit sanju sankar sankaran sanya saraf sarasvati
sarfaraz sarin sarita sarkaar sarla sarma sarna saroj saroja sastry sathe sathvik satish satnam satpal satyam satyendra saumya saurabh
savant savita sawhney saxena sebastian sehgal sekhon selvam selvi sengupta senthil serena seshadri sethi setty shaah shaanta shabana shabbir
shabnam shafiq shahid shahnaz shahrukh shaikh shailendra shailesh shakeel shakuntala shalini shalu shambhu shankar shanker shantanu sharad
sharaf sharda sharif sharma sharmila shashank shashi shashikant shaukat shaurya sheeba sheela sheikh shekh shekhar shenoy shere sherpa sheth
shetty shilpa shinde shireen shirke shiv shiva shivaali shivam shivani shivansh shivkumar shourya shravya shreya shridhar shrikant shripti
shrivaastav shrivastava shroff shruti shubham shukla shweta shyaam shyaamal shyaamla sibal siddhaarth siddiki siddique siddiqui sidhu
sikandar simon simran singh singhal sinh sinha sita sivakumar smita sneha snehal sodhi sohail sohel solanki soman somnath sonal sonali sonam
soni sonia sonu sood soren soumya sreenivas sridhar srinivasan srivastava steephan stephen subbulakshmi subhaash subhadra subramaniam
subramanian subramanyam sudarshan sudarshana sudha sudhakar sudhanshu sudheer sudiksha sufiya suhani sujata sujit sukhwinder sulbha sule
sulochana sultana sumaiya suman sumantr sumathi sumit sumitra sumna sumti sundaram sundari sunder suneel sunita suniti sunny supriya surekha
surendr surendra suresh suri sushant sushil sushila sushma sushmita suvarna svapan svapnil svinder swaminathan swamy swarnalata swati syed
taambe tabassum tahir tailor talwar tamaang tamanna tanay tandan tandon taneja tanish tanmay tanmayi tanu tanuja tanveer tanvi tanya tapas
tariq tarun tejas tejaswini tella tendulkar tenjing tenzin thaapa thaker thakkar thakur thaman thangam theodore thomas timothy tivaari tomar
tripathi tripti trishna tristan trivedi triveni triya trupti tudu turvi tushar tyagi ubika udant udarsh udyati ujjwal uma umesh upadhriti
upadhyay uppal urishilla urmi urmila urvashi urvi usha usman usmani vaangachuk vaasishth vaibhav vaishali vaishnavi vamakshi vanita vansha
vanya varenya varghese vargis varkey varma varsha varty varughese varun vasana vasant vasanta vasatika vasudev vasudevan vasudha vasundhara
veda vedant vedhika vedika veena velu venkat venkataesan venkataraman venkatesh venkateshwar verma vibha vihaan vijay vijaya vijayalakshmi
vikram vikrant vimala vimla vinay vinaya vinayak vincent vineet vineeta vinod vipin vipul viraj virendra virk vishnu vishwakarma vishwanath
viswanathan vivaan vivek vohra vora vrinda vrishti vyanjana vyas wable wadhwa wagle wahab waida wakeeta walia wangchuk warda warhi warinder
warjas warrier waseem wason william wishi wriddhish wridesh wyatt xalak xavier xiti yaadav yachana yadavi yagnesh yahvi yamini yash yashasvi
yashawini yashica yashoda yashodhara yashvi yashwant yasin yasmin yasti yatan yatin yauvani yochana yogendra yogesh yogita yohannan yoshita
yunus yusuf yutika zacharia zachariah zafar zaheer zaid zaidi zainab zaitra zakir zansi zarna zashil zayan zeba zeenat zilmil zinal zoya
zubair
""".split()

# Also everyday words ("hospital mein bharti", "tulsi ka kaadha", "iske kaaran"): only a name next to another name, or in
# "X ji", "X ne" and the like (see _listed_names in redaction.py).
EVERYDAY = """
aachaary aachal aadi aarti amar amrit angel ankur anmol anne anubhav anupam asma aurora ayushman azad babu badal bahri bail bala balan bali
balvan bandi barkha barman basant bath batta bera bhaarat bharti bhavana bhavna bina bindu bivi bora brahma chad chaman chameli chana
chanchal chanda chandani charan chavvi chetan chetna chirag chitra contractor daas dani dara darpan darshan dash date dave deep dhar divan
ekta falak faraj finn forum ganga gauhar gola gole govinda guha hans hardik hari indr jack jagat jani jauhar jaya jayanti jeet jeevika
jhalak jyotish kaali kaam kaanta kaashi kadam kajal kale kalpana kamal kanchan kant kara karan kari karma karn kata khaan khalsa khare
khushboo komal kota kumaari lala lama lanka lekha logan loyal lucky maadhvi maala maalik maanav maaya madhur mahaatma mahal maharaj mahima
mall mamta manan mand mandal mane mangal mani mann manthan mason master merchant mistri more mubarak muni naath nagar nand nanda nasha natt
neel nidhi nidra nigam nihal nirmal nity nitya ojasvi owen padm pahal pai palan pall palla pandit pant parag paras patla paul prabhu
pradhaan prakaash prasaad prasann pratibha pratik pratima prerna prithvi pushti qabil raagini raajy raavan raay rachit rachna rai rakhi
raksha rama ratan rati ratn raval reshmi rishi ritu ruchi sadhana sadhna sagar saksham sakshi sama samaksh samar samarth sane sani sanket
sant santosh sapna sara saral saran sarthak sati satya seema sen seth shakti shama shan shani sharm sheetal shesh shobha shraddha shreshth
shri shyaama sitaara siya smriti sura sury surya svaami svarn taara tank tarak tata teerth toor tulsi ucchal uday umang unnati unni upasna
upkaar upma utkarsh uttam vaidya vala vandana vasa ved veer victor vidhi vidya vijya vikas vimal vishaal vritti wali warrior watika wazir
widisha yogi yuvraj zehaan
""".split()


# Cities and towns. Left out because they are also ordinary words: Gaya ("ghar gaya"), Puri, Surat, Kota, Mandi, Guna, Pali, Sagar.
# "Kota se aaya hoon" is still caught by its phrase.
CITIES = """
andheri bandra barodra bhuvaneshvar bhuvneshvar borivali dwarka hajaribag hajaribagh madgaon madgaanv noeda panchakula raachi ranchi rohini saket
ahamdabad bengluru bangalaur bangalor kochchi dilli guvahati gvaliyar haidrabad haidarabad ilahabad indaur jaypur kalkatta koyambatur koyambattur lakhnau
ludhiyana maisur mangalaur mangalur mujaffarnagar mujaffarpur raypur shilang shrinagar thiruvnantpuram tiruvanantapuram tiruvnantapuram trivendram
udaypur vadodra varansi vishakhapattanam vishakhapatnam gangatok panjim navi
agartala agra ahmedabad ahmadabad aizawl ajmer akola aligarh allahabad alwar amravati ambala amritsar asansol aurangabad ayodhya azamgarh
badaun bagalkot bahraich balasore ballia bangalore bengaluru baran bardhaman bareilly bareli barmer baroda bathinda begusarai belagavi
belgaum bellary bhagalpur bharatpur bharuch bhavnagar bhilai bhilwara bhimavaram bhiwandi bhiwani bhopal bhubaneswar bhuj bijapur bijnor
bikaner bilaspur bokaro bulandshahr bundi burhanpur calicut chandigarh chandrapur chennai chhapra chhindwara chittorgarh chittoor churu
coimbatore cuttack darbhanga darjeeling davangere dehradun delhi deoghar deoria dewas dhanbad dharamshala dharmashala dhule dibrugarh
dimapur dindigul dungarpur durgapur ernakulam erode etawah faizabad faridabad faridkot farrukhabad fatehpur firozabad firozpur gandhidham
gandhinagar gangtok ghaziabad ghazipur giridih gonda gorakhpur gulbarga guntur gurdaspur gurgaon gurugram guwahati gwalior haldwani hapur
hardoi haridwar hazaribagh hisar hoshiarpur hospet hosur howrah hubli hyderabad imphal indore itanagar jabalpur jagdalpur jaipur jaisalmer
jalandhar jalaun jalgaon jalna jamnagar jammu jamshedpur jaunpur jhalawar jhansi jhunjhunu jodhpur jorhat junagadh kakinada kalaburagi
kannur kanpur kanyakumari kapurthala karaikudi karimnagar karnal karur kasganj katihar katni khammam khandwa kharagpur kochi kohima kolhapur
kolkata kollam koraput korba kottayam kozhikode kurnool kurukshetra latur leh lucknow ludhiana madurai mahbubnagar malappuram malda
mangalore mangaluru mathura meerut mehsana mirzapur moradabad motihari mumbai munger muzaffarnagar muzaffarpur mysore mysuru nadiad
nagercoil nagpur nainital nalgonda nanded nashik nasik navsari nellore nizamabad noida ooty osmanabad palakkad palanpur panchkula panipat
panaji pathankot patiala patna pithoragarh pondicherry porbandar prayagraj puducherry pune raebareli raichur raigarh raipur rajahmundry
rajkot rajsamand rameshwaram rampur ranchi ratlam ratnagiri rishikesh rohtak roorkee rourkela saharanpur salem samastipur sambalpur sangli
sangrur satara satna shillong shimla shimoga sholapur sikar silchar siliguri sirsa sitapur siwan solapur sonipat srinagar sultanpur tezpur
thane thanjavur thiruvananthapuram thoothukudi thrissur tiruchirappalli tirunelveli tirupati tiruppur tonk trichy trivandrum tumkur
tuticorin udaipur udupi ujjain unnao vadodara valsad vapi varanasi banaras vellore vidisha vijayawada visakhapatnam vizag warangal wardha
yamunanagar yavatmal
""".split()


def sound(word):
    """One key for spellings of the same name: Pooja/puja, Rajesh/raajesh, Verma stays apart from Varma (both are listed)."""
    word = word.lower()
    for a, b in (("ph", "f"), ("aa", "a"), ("ee", "i"), ("oo", "u"), ("w", "v"), ("ksh", "x"), ("q", "k"), ("z", "j")):
        word = word.replace(a, b)
    return re.sub(r"(.)\1", r"\1", word)


SOUNDS = {sound(name) for name in NAMES} | {"mairi"}  # "मैरी"
# Ordinary words that sound like a name in the list (Saeed, Datta, Rao, Mary, Sumit, Vishnu, Bhalla).
ORDINARY = {"said", "saaid", "data", "raw", "marry", "summit", "vishaanu", "vishanu", "bhala", "bhale", "bhali"}


def _without_a(key):
    """Whisper adds or drops a short "a": "guraprit" for Gurpreet, "mahendr" for Mahendra."""
    return key[:1] + key[1:].replace("a", "")


LONG_SOUNDS = {k for k in map(_without_a, SOUNDS) if len(k) >= 6}


def is_name(word):
    if word.lower() in ORDINARY:
        return False
    key = sound(word)
    return key in SOUNDS or _without_a(key) in LONG_SOUNDS


CITY_SOUNDS = {sound(city) for city in CITIES}


def is_city(word):
    return sound(word) in CITY_SOUNDS
