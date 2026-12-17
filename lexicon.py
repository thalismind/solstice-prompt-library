"""Curated word lists and the category tree for the Solstice Prompt Library.

Category ids are "Top/Leaf" paths. ``LEXICON`` assigns words and phrases by hand; anything not listed here gets its
category from ``data/categories.tsv`` (WordNet and LLM-assisted passes, see the README) or falls into Other.
"""

# --- normalisation -----------------------------------------------------------------------------------------------------
IRREGULAR_PLURALS = {
    "men": "man", "women": "woman", "children": "child", "feet": "foot", "teeth": "tooth", "geese": "goose", "mice": "mouse",
    "lice": "louse", "oxen": "ox", "people": "person", "cacti": "cactus", "fungi": "fungus", "dice": "dice", "leaves": "leaf",
    "knives": "knife", "wolves": "wolf", "halves": "half", "shelves": "shelf", "loaves": "loaf", "scarves": "scarf",
    "hooves": "hoof", "elves": "elf", "dwarves": "dwarf", "thieves": "thief", "calves": "calf", "wives": "wife", "lives": "life",
    "sheaves": "sheaf", "wharves": "wharf", "staves": "staff", "octopi": "octopus", "larvae": "larva", "antennae": "antenna",
    "vertebrae": "vertebra", "criteria": "criterion", "phenomena": "phenomenon", "bacteria": "bacterium", "data": "data",
    "fish": "fish", "sheep": "sheep", "deer": "deer", "moose": "moose", "series": "series", "species": "species",
    "tomatoes": "tomato", "potatoes": "potato", "heroes": "hero", "echoes": "echo", "volcanoes": "volcano", "mangoes": "mango",
    "dominoes": "domino", "torpedoes": "torpedo", "buffaloes": "buffalo", "mosquitoes": "mosquito",
}
# plural-looking words that are their own entry (never merged into a singular)
KEEP_PLURAL = {
    "glasses", "sunglasses", "eyeglasses", "pants", "trousers", "shorts", "jeans", "scissors", "goggles", "tongs", "binoculars",
    "pliers", "overalls", "clothes", "news", "headphones", "earphones", "earmuffs", "leggings", "tights", "suspenders", "pajamas",
    "pyjamas", "spectacles", "chess", "dice", "billiards", "darts", "bellows", "shears", "tweezers", "clippers", "maracas",
    "bongos", "sprinkles", "oats", "bangs", "sideburns", "dreadlocks", "pigtails", "handcuffs", "castanets", "stairs",
}
# singular candidates that must not absorb a plural ("glass" <- "glasses" is handled by KEEP_PLURAL)
NOT_SINGULAR = {"bu", "ga", "len", "canva", "atla", "bia", "pelvi", "iri", "chao", "cosmo", "tenni", "ha", "wa", "thi",
                "ye", "ru", "pu", "pea", "new", "dres", "tre", "goo", "ax", "bas", "boa", "bonu", "plu", "toga", "lotu"}

PHRASE_NPMI = {2: 0.22, 3: 0.30, 4: 0.35}

STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "nor", "of", "in", "on", "at", "to", "into", "onto", "from", "by", "for", "with",
    "without", "as", "is", "are", "be", "been", "being", "was", "were", "it", "its", "his", "her", "their", "them", "they",
    "he", "she", "him", "this", "that", "these", "those", "there", "here", "which", "who", "whose", "what", "where", "while",
    "than", "then", "so", "very", "too", "also", "just", "only", "not", "no", "own", "each", "every", "some", "any", "one's",
    "has", "have", "having", "had", "can", "will", "would", "could", "should", "may", "might", "must", "do", "does", "did",
    "s", "t", "it's", "out", "off", "up", "over", "under", "about", "around", "through", "between", "against", "along",
    "across", "behind", "beside", "below", "above", "near", "inside", "outside", "upon", "within", "via", "per", "like",
    "our", "your", "my", "me", "you", "we", "us", "i", "itself", "themselves", "herself", "himself", "both", "either",
    "all", "other", "another", "such", "same", "more", "most", "less", "least", "much", "many", "few", "several",
}

# --- category tree -----------------------------------------------------------------------------------------------------
# section -> top -> leaves. Category ids are "Top/Leaf".
TREE = {
    "Subjects": {
        "People": ["Roles & professions", "Fantasy folk & classes", "Body & appearance", "Hair & facial hair"],
        "Animals": ["Mammals", "Birds", "Fish & sea life", "Reptiles & amphibians", "Insects & bugs", "Dinosaurs & prehistoric",
                    "Animal parts"],
        "Creatures": ["Monsters & mythic beasts", "Undead & spirits", "Demons & fiends", "Slimes, elementals & constructs",
                      "Aliens & robots"],
        "Plants": ["Trees & shrubs", "Flowers", "Plants, herbs & grasses", "Fungi", "Plant parts"],
        "Food & drink": ["Fruit & nuts", "Vegetables", "Dishes & meals", "Bread, baking & sweets", "Drinks",
                         "Ingredients & pantry"],
        "Objects": ["Weapons", "Armour & shields", "Magic & alchemy", "Tools & hardware", "Furniture & household",
                    "Kitchen & tableware", "Containers & storage", "Electronics & machines", "Toys, games & sports", "Music",
                    "Books, stationery & office", "Jewellery & gems", "Treasure, money & keys", "Medical & science",
                    "Lighting & fire", "Signs, flags & decorations", "Holidays & festivals", "Other objects"],
        "Clothing": ["Clothing", "Headwear", "Footwear", "Accessories & bags"],
        "Vehicles": ["Land vehicles", "Watercraft", "Aircraft & spacecraft", "Vehicle parts"],
        "Places": ["Buildings & structures", "Building parts", "Landscape & terrain", "Street & outdoor"],
        "Nature & sky": ["Sky, space & weather", "Elements & effects", "Rocks & minerals"],
        "Symbols & UI": ["Icons, symbols & UI", "Text, letters & numbers"],
        "Parts & details": ["Parts & details"],
    },
    "Attributes": {
        "Colour": ["Basic colours", "Shades & tones", "Colour modifiers", "Colour compounds"],
        "Look": ["Pattern & texture", "Material", "Shape & form", "Size & proportion", "Condition & age", "Light & finish",
                 "Style, era & culture", "Mood & expression", "Other descriptors"],
    },
    "Composition": {
        "Composition": ["View", "Facing & direction", "Pose & action", "Position & layout", "Count & quantity", "Framing"],
    },
    "Other": {
        "Grammar": ["Function words"],
        "Other": ["Uncategorised"],
    },
}


def leaves():
    for sec, tops in TREE.items():
        for top, ls in tops.items():
            for leaf in ls:
                yield sec, top, leaf, f"{top}/{leaf}"


LEAF_IDS = {cid for *_, cid in leaves()}

# --- hand-assigned words and phrases -----------------------------------------------------------------------------------
_COLOURS_BASIC = "red orange yellow green blue purple pink brown black white grey gray gold silver cream tan beige teal cyan violet magenta"
_COLOUR_SHADES = """navy olive mint lavender maroon lime mustard turquoise lilac crimson amber ivory khaki burgundy charcoal scarlet azure
 cobalt indigo ochre sepia umber ruby emerald sapphire jade coral salmon peach plum rust copper bronze brass golden blonde auburn
 chestnut mahogany taupe mauve fuchsia aqua aquamarine cerulean vermilion russet rose rosy sienna sand sandy honey-coloured ginger
 tawny ash ashen slate pewter steel-grey off-white bone-white pearl pearly lemon chartreuse periwinkle cornflower sky-blue blood-red
 wine claret cherry-red brick-red rose-pink hot-pink baby-blue royal-blue forest-green sea-green moss-green bottle-green dun fawn
 buff sable ebony jet raven platinum champagne apricot tangerine saffron butterscotch caramel cinnamon chocolate coffee mocha
 espresso cocoa tea-green celadon viridian verdigris pistachio avocado sage seafoam cyan-blue ultramarine lapis denim steel-blue
 powder-blue ice-blue midnight orchid heliotrope amethyst wisteria raspberry strawberry-blonde flaxen silvery greyish brownish reddish
 yellowish greenish bluish pinkish purplish orangey whitish blackish multicoloured multicolour rainbow colourful monochrome
 two-tone two-toned tricolour iridescent opalescent""".split()
_COLOUR_MODS = "dark light pale bright deep pastel neon vivid muted dull dusty faded rich warm cool soft saturated desaturated darker lighter brighter paler hot dim"
LEXICON = {
    "Colour/Basic colours": _COLOURS_BASIC,
    "Colour/Shades & tones": " ".join(_COLOUR_SHADES) + ", navy blue, mint green, mustard yellow, lime green, sky blue, hot pink, olive green, golden yellow, golden brown, light blue, dark brown, dark grey, pale blue, dark green, dark red, dark blue, pale green, pale grey, dark purple, black and white, red and white, blue and white, pink and white",
    "Colour/Colour modifiers": _COLOUR_MODS,
    "Composition/View": """view front-view side-view top-down overhead isometric profile underside elevation bird's-eye three-quarter
        top-view, front view, side view, back view, top view, three-quarter view, rear view, bottom view, seen from above, seen from below,
        seen from the side, seen from behind, from above, from below, from behind, low angle, high angle""",
    "Composition/Facing & direction": """facing pointing left right up down front-left front-right back-left back-right up-left up-right
        down-left down-right upward upwards downward downwards leftward rightward sideways forward forwards backward backwards
        diagonal diagonally away toward towards clockwise anticlockwise counterclockwise inward outward,
        facing left, facing right, facing the viewer, facing away, facing front-left, facing front-right, facing back-left,
        facing back-right, facing forward, facing up, facing down, pointing up, pointing down, pointing left, pointing right,
        pointing up-left, pointing up-right, pointing down-left, pointing down-right, head turned, head turned left,
        head turned right, looking up, looking down, looking left, looking right, looking back""",
    "Composition/Pose & action": """standing sitting lying kneeling crouching walking running jumping leaping flying swimming floating
        hovering perched resting sleeping asleep curled coiled rearing charging attacking lunging swinging throwing casting
        holding carrying wielding raising raised lowered waving pointing reaching climbing crawling dancing fighting guarding
        blocking aiming shooting firing drawing reading writing playing singing roaring howling growling hissing barking
        eating drinking cooking digging fishing riding driving pulling pushing lifting stretching flexing bowing praying
        meditating posing squatting leaning hunched slouching striding marching sneaking prowling stalking diving gliding
        soaring grazing pecking sniffing licking yawning stance pose idle action mid-leap mid-stride mid-swing mid-air upright,
        sitting upright, standing upright, lying down, curled up, curled up asleep, wings spread, wing spread, spread wing,
        arms crossed, arms raised, arm raised, hand on hip, hands on hips, arms out, one arm raised, legs crossed, sitting cross-legged,
        on all fours, on its back, on its side, mid-jump, battle stance, fighting stance, casting a spell""",
    "Composition/Position & layout": """centre center centred middle edge corner top bottom upper lower left-hand right-hand inside outside
        beside behind below above under underneath atop between surrounded flanked stacked piled scattered row column
        grid layout arranged overlapping lined background foreground border frame framed isolated alone together apart,
        lower left, lower right, upper left, upper right, top left, top right, bottom left, bottom right, on top, in front,
        on the left, on the right, handle on the right, handle on the left, side by side, back to back""",
    "Composition/Count & quantity": """one two three four five six seven eight nine ten eleven twelve thirteen fifteen twenty hundred
        dozen half single double triple twin twins pair couple trio several few many multiple numerous lone sole both
        each every no none empty full set group bunch cluster handful stack pile row rows quartet,
        a pair of, pair of, a few, a group of, a set of, a stack of, a pile of, a row of, a bunch of, a cluster of""",
    "Composition/Framing": """bust portrait close-up closeup headshot full-body full-length waist-up chest-up shoulder-up thigh-up
        knee-up cropped crop sprite icon tile emblem, shown from the chest, close crop, full body, head and shoulders""",
    "Look/Size & proportion": """small large big tiny huge giant little mini miniature massive enormous tall short long wide narrow
        thick thin slim slender broad stubby squat chunky compact oversized petite tiny-headed long-legged short-legged
        long-necked long-tailed short-tailed elongated stretched flat deep shallow high low medium mid-sized full-size
        half-size life-size bulky hefty heavy light lightweight skinny lanky stout plump fat lean wee towering colossal""",
    "Look/Shape & form": """round rounded square squared rectangular triangular oval circular spherical cylindrical conical cubic
        cube sphere cylinder cone pyramid disc disk ring loop spiral coil coiled curved curving bent straight angled angular
        pointed pointy sharp blunt jagged serrated spiky spiked tapered tapering flared hooked forked branching zigzag wavy
        curly crooked twisted domed dome arched hollow boxy blocky bulbous teardrop crescent star-shaped heart-shaped
        diamond-shaped egg-shaped leaf-shaped cross-shaped t-shaped u-shaped v-shaped x-shaped y-shaped l-shaped s-shaped
        c-shaped faceted ridged ribbed fluted scalloped notched stepped tiered layered segmented hexagonal octagonal
        pentagonal six-sided eight-sided four-pointed five-pointed six-pointed eight-pointed knobbly lumpy bumpy symmetrical
        asymmetric asymmetrical oblong crescent-shaped ring-shaped fan-shaped bell-shaped cone-shaped bowl-shaped""",
    "Look/Pattern & texture": """striped stripe stripes dotted dots spotted spots speckled speckle polka checkered checked chequered
        plaid tartan gingham houndstooth paisley floral zigzag chevron herringbone argyle camouflage camo mottled marbled
        swirled swirly patterned pattern patterns print printed embroidered quilted woven knitted textured smooth rough
        scaly furry fluffy fuzzy shaggy hairy feathery feathered grainy gritty glittery sparkly studded riveted engraved
        etched carved embossed filigree lattice mesh honeycomb tiled mosaic patchwork banded ringed veined freckled
        dappled brindled tabby texture motif ornament ornamented ornate decorated decoration,
        polka dot, polka dots, zigzag pattern, checkered pattern, plaid pattern, diamond pattern, swirl pattern, vertical stripe,
        horizontal stripe, zigzag stripe, zigzag band""",
    "Look/Material": """wood wooden metal metallic iron steel gold golden silver brass bronze copper tin pewter chrome aluminium
        aluminum lead stone rock marble granite slate sandstone obsidian clay ceramic porcelain terracotta glass crystal
        crystalline plastic rubber leather suede fur wool woollen cotton silk linen velvet satin lace denim canvas burlap
        felt fabric cloth paper cardboard parchment wax bone ivory horn shell pearl straw wicker bamboo rattan reed cork
        concrete brick plaster enamel lacquer lacquered jade amber resin vinyl nylon polyester foam sponge gemstone
        stained-glass ice icy wrought cast-iron stainless gilded gilt woody wooden-handled,
        cast iron, clear glass, stained glass, grey metal, brown leather, grey stone, black iron, grey steel""",
    "Look/Condition & age": """old new ancient antique vintage worn weathered rusty rusted rust broken cracked chipped dented scratched
        scuffed torn tattered ragged frayed faded stained dirty dusty muddy grimy mossy overgrown rotten rotting moldy
        mouldy withered wilted dried dead fresh clean shiny-new pristine damaged ruined battered patched repaired abandoned
        burnt burned charred melted melting frozen wet soggy dripping cracked-open shattered splintered bent tarnished
        corroded crumbling decayed eroded aged elderly young youthful brand-new used well-worn half-eaten bitten,
        bite taken, rust patch""",
    "Look/Light & finish": """glowing glow glows shiny shine glossy gloss matte polished sheen shimmering shimmer sparkling sparkle
        glittering glinting gleaming luminous radiant lit unlit bright dim shadowed shadow shaded shading highlight highlights
        highlighted reflective reflection translucent transparent opaque clear frosted iridescent neon fluorescent
        phosphorescent bioluminescent incandescent fiery flaming burning smouldering lustrous satin-finish metallic-sheen
        backlit rim-lit outline outlined,
        glossy highlight, white highlight, dark outline""",
    "Look/Style, era & culture": """medieval fantasy sci-fi futuristic steampunk cyberpunk dieselpunk retro vintage modern contemporary
        classic classical victorian edwardian baroque gothic rococo art-deco deco nouveau renaissance roman greek egyptian
        viking norse celtic samurai ninja aztec mayan tribal rustic industrial military royal regal imperial colonial
        western cowboy pirate nautical oriental traditional folk festive holiday christmas halloween easter tropical
        arctic desert alien cosmic magical mystical arcane enchanted cursed holy divine demonic infernal celestial
        elven dwarven orcish post-apocalyptic prehistoric stone-age bronze-age iron-age cartoon cartoonish chibi kawaii
        minimalist ornamental ceremonial formal casual sporty punk goth gothic-style art-nouveau mid-century space-age
        atomic-age pixel 8-bit 16-bit""",
    "Look/Mood & expression": """happy sad angry scary cute friendly fierce menacing grumpy cheerful smiling smile frowning frown
        laughing crying scared afraid surprised shocked sleepy tired bored calm serene peaceful proud shy nervous worried
        confused curious determined evil sinister creepy spooky eerie cheeky playful mischievous sly smug kind gentle
        stern serious grim gloomy joyful excited menace snarling grinning grin scowling scowl pouting blushing winking
        wink teary tearful furious mad annoyed content dreamy dazed dizzy sick lovestruck adorable fearsome terrifying
        intimidating majestic noble elegant graceful regal heroic brave cowardly goofy silly funny comical dramatic
        expression mood emotion neutral blank stoic wise wild feral tame,
        open mouth, closed eye, closed eyes, smiling face, wide eyes""",
    "People/Body & appearance": """adult man woman person figure people body skin skinned muscular athletic heavyset stocky slim slender
        thin plump curvy petite tall short broad-shouldered middle-aged older elderly old-aged senior mature bearded
        clean-shaven freckled tattooed scarred pale-skinned dark-skinned brown-skinned tan-skinned olive-skinned
        fair-skinned light-skinned green-skinned blue-skinned grey-skinned red-skinned purple-skinned pale dark-haired
        red-haired blond-haired male female masculine feminine face cheek cheeks chin jaw forehead nose lips lip mouth
        eye eyes eyebrow eyebrows eyelash eyelashes freckles wrinkles dimple ear ears neck shoulder shoulders chest arm arms
        hand hands finger fingers wrist elbow knee knees leg legs foot feet toe toes waist hip hips back belly stomach
        torso build physique posture,
        adult man, adult woman, old man, old woman, bearded man, bald man, heavyset man, dark-skinned woman""",
    "People/Hair & facial hair": """hair hairstyle haircut bald balding shaved shaven ponytail pigtails braid braids braided plait
        bun topknot bob bangs fringe curls curly wavy straight long-haired short-haired dreadlocks afro mohawk mullet buzz
        crew-cut undercut sideburns beard moustache mustache goatee stubble whiskers blonde blond brunette redhead auburn
        silver-haired grey-haired white-haired shoulder-length chin-length waist-length,
        blonde hair, brown hair, black hair, grey hair, white hair, red hair, long hair, short hair, shaved head, white beard""",
    "Grammar/Function words": " ".join(sorted(STOPWORDS)),
}


def lexicon_map():
    """word/phrase -> list of category ids (primary first). In each LEXICON value the text before the first comma is a
    list of single words; every later comma-separated chunk is one phrase."""
    out = {}
    for cid, text in LEXICON.items():
        assert cid in LEAF_IDS, cid
        chunks = text.split(",")
        items = chunks[0].split() + [" ".join(c.split()) for c in chunks[1:] if c.strip()]
        for p in items:
            lst = out.setdefault(p, [])
            if cid not in lst:
                lst.append(cid)
    return out

# US -> UK spellings used in the captions (the checker suggests the caption spelling)
SPELLING = {
    "color": "colour", "colors": "colours", "colored": "coloured", "colorful": "colourful", "gray": "grey", "grayish": "greyish",
    "armor": "armour", "armored": "armoured", "center": "centre", "centered": "centred", "jewelry": "jewellery",
    "theater": "theatre", "favorite": "favourite", "flavor": "flavour", "honor": "honour", "harbor": "harbour",
    "mold": "mould", "moldy": "mouldy", "molded": "moulded", "plow": "plough", "aluminum": "aluminium", "tire": "tyre",
    "tires": "tyres", "mustache": "moustache", "pajamas": "pyjamas", "donut": "doughnut", "fiber": "fibre", "meter": "metre",
    "liter": "litre", "odor": "odour", "vapor": "vapour", "rumor": "rumour", "glamor": "glamour", "neighbor": "neighbour",
    "catalog": "catalogue", "axe": "axe", "ax": "axe", "sulfur": "sulphur", "cozy": "cosy", "gage": "gauge", "pediatric": "paediatric",
    "woolen": "woollen", "jeweled": "jewelled", "traveler": "traveller", "labeled": "labelled", "barreled": "barrelled",
    "checkered": "chequered", "skeptical": "sceptical", "somber": "sombre", "saber": "sabre", "scepter": "sceptre",
    "luster": "lustre", "caliber": "calibre", "gray-blue": "grey-blue", "gray-green": "grey-green", "dark-gray": "dark-grey",
}
