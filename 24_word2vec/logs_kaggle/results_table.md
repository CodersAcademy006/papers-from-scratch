| variant | sem | syn | all (covered) | all (uncovered=wrong) | top-30k all | WordSim rho | examples | train s |
|---|---|---|---|---|---|---|---|---|
| sg_ns | 0.146 | 0.260 | 0.213 | 0.194 | 0.286 | 0.657 | 151,737,777 | 2133 |
| sg_hs | 0.326 | 0.239 | 0.275 | 0.251 | 0.354 | 0.694 | 151,774,982 | 5449 |
| cbow_ns | 0.019 | 0.024 | 0.022 | 0.020 | 0.028 | 0.358 | 25,294,031 | 957 |
| cbow_hs | 0.125 | 0.128 | 0.127 | 0.116 | 0.163 | 0.529 | 25,291,534 | 1709 |

### nearest neighbours, sg_ns
- france: belgium spain italy netherlands alsace vichy napol napoleon
- king: pretender valdemar wenceslaus canute anjou lothair fealty pepin
- january: march december february april september november july june
- dog: keeshond dogs breed cat hound breeds hounds rat
- computer: computers hardware programmable edvac computing bootstrap bios minicomputer
- run: running runs starter ran scoreboard flyer drivers relocating
- good: bad luck everybody egun surely damn everyone deadlines
- paris: rodin venice montparnasse bordeaux bologna conservatoire france louvre
- two: three zero five four six one seven eight
- red: blue yellow green white purple black stripes jerseys
### nearest neighbours, sg_hs
- france: belgium spain amiens cedes toulouse italy netherlands nazaire
- king: vii canute crowned pretender strategos coemperor wenceslaus valois
- january: december february march july june april october november
- dog: dogs sighthound keeshond azawakh hairless dachshund badger basenji
- computer: computers hardware hardwired computing reconfigurable microcomputer peripherals pda
- run: running runs ran starter unlocked unearned debugged home
- good: bad make scoundrel justifiably indefinable whatever luck honest
- paris: conservatoire chapelle universelle cimeti bourget grenoble montparnasse palais
- two: three four zero five one six seven eight
- red: blue yellow white green stripes purple jerseys brindle
### nearest neighbours, cbow_ns
- france: spain poland italy russia germany netherlands austria annexed
- king: pope emperor queen lord bishop prince constantine elizabeth
- january: june december february april july march november october
- dog: quixote shirt ain wanna agony monster crazy shirts
- computer: digital software electronic design computers audio linux computing
- run: running track launch sold runs up sales test
- good: bad doing someone anyone knows everything something knowing
- paris: lincoln vienna expedition crowned residence rose lieutenant churchill
- two: four three zero five six seven apr utc
- red: green white blue black cross ice bridge yellow
### nearest neighbours, cbow_hs
- france: spain italy russia netherlands germany belgium portugal poland
- king: vii son iii prince iv throne crowned constantine
- january: february december november june march july october april
- dog: dogs cat breed bear breeds shepherd wild bird
- computer: computers hardware graphics digital computing application applications software
- run: runs running home hit ran finish drivers move
- good: bad something luck really how anything doing everyone
- paris: vienna strasbourg bologna louvre munich london florence leipzig
- two: three four five zero six seven one eight
- red: green blue white yellow black purple orange cross
