from dataclasses import dataclass


@dataclass(frozen=True)
class StateRecord:
    name: str
    country: str
    kind: str  # "Indian State", "Indian Union Territory", "US State"
    capital: str
    region: str
    code: str
    details: str


INDIAN_STATES: tuple[StateRecord, ...] = (
    StateRecord("Andhra Pradesh", "India", "Indian State", "Amaravati", "South India", "AP", "Known for Telugu culture, Tirupati temple, Visakhapatnam port, and Krishna-Godavari deltas."),
    StateRecord("Arunachal Pradesh", "India", "Indian State", "Itanagar", "Northeast India", "AR", "Known as the Land of Dawn-Lit Mountains, bordering China, Bhutan, and Myanmar."),
    StateRecord("Assam", "India", "Indian State", "Dispur", "Northeast India", "AS", "Famous for Assam tea, the Brahmaputra River, and Kaziranga National Park's one-horned rhinos."),
    StateRecord("Bihar", "India", "Indian State", "Patna", "East India", "BR", "Home to ancient Nalanda and Bodh Gaya along the Ganga plains."),
    StateRecord("Chhattisgarh", "India", "Indian State", "Raipur", "Central India", "CG", "Rich in forests, waterfalls like Chitrakote, and steel and mineral industries."),
    StateRecord("Goa", "India", "Indian State", "Panaji", "West India", "GA", "India's smallest state by area, famed for Konkan beaches and Indo-Portuguese heritage."),
    StateRecord("Gujarat", "India", "Indian State", "Gandhinagar", "West India", "GJ", "Known for Gir lions, Rann of Kutch, textiles, petrochemicals, and a long Arabian Sea coastline."),
    StateRecord("Haryana", "India", "Indian State", "Chandigarh", "North India", "HR", "Major agricultural and automotive/IT hub (Gurugram) surrounding Delhi."),
    StateRecord("Himachal Pradesh", "India", "Indian State", "Shimla", "North India", "HP", "Himalayan state known for hill stations like Manali and Dharamshala, apples, and hydropower."),
    StateRecord("Jharkhand", "India", "Indian State", "Ranchi", "East India", "JH", "Known for mineral wealth, steel cities like Jamshedpur, and Chota Nagpur plateau forests."),
    StateRecord("Karnataka", "India", "Indian State", "Bengaluru", "South India", "KA", "India's technology capital (Bengaluru), Mysuru heritage, coffee estates in Coorg, and Hampi."),
    StateRecord("Kerala", "India", "Indian State", "Thiruvananthapuram", "South India", "KL", "Known for backwaters, spice trade, high literacy, and lush Western Ghats."),
    StateRecord("Madhya Pradesh", "India", "Indian State", "Bhopal", "Central India", "MP", "Heart of India, known for Khajuraho, Sanchi Stupa, and tiger reserves like Kanha."),
    StateRecord("Maharashtra", "India", "Indian State", "Mumbai", "West India", "MH", "Home to India's financial capital Mumbai, Pune's tech/education hub, and Ajanta-Ellora caves."),
    StateRecord("Manipur", "India", "Indian State", "Imphal", "Northeast India", "MN", "Known for Loktak Lake, classical Manipuri dance, and rich sporting culture."),
    StateRecord("Meghalaya", "India", "Indian State", "Shillong", "Northeast India", "ML", "Known as the Abode of Clouds, featuring Cherrapunji, Mawsynram, and living root bridges."),
    StateRecord("Mizoram", "India", "Indian State", "Aizawl", "Northeast India", "MZ", "Mountainous northeastern state known for bamboo forests and Mizo folk culture."),
    StateRecord("Nagaland", "India", "Indian State", "Kohima", "Northeast India", "NL", "Known for the Hornbill Festival, Naga hills, and diverse tribal heritage."),
    StateRecord("Odisha", "India", "Indian State", "Bhubaneswar", "East India", "OD", "Known for Konark Sun Temple, Puri Jagannath Temple, Chilika Lake, and Odissi dance."),
    StateRecord("Punjab", "India", "Indian State", "Chandigarh", "North India", "PB", "Land of five rivers, known for fertile agriculture, Golden Temple in Amritsar, and Bhangra."),
    StateRecord("Rajasthan", "India", "Indian State", "Jaipur", "North India", "RJ", "India's largest state by area, famous for the Thar Desert, Jaipur's Pink City, and Udaipur forts."),
    StateRecord("Sikkim", "India", "Indian State", "Gangtok", "Northeast India", "SK", "Himalayan state home to Kangchenjunga and India's first fully organic farming state."),
    StateRecord("Tamil Nadu", "India", "Indian State", "Chennai", "South India", "TN", "Known for Dravidian temple architecture, Tamil literature, and major auto/manufacturing hubs."),
    StateRecord("Telangana", "India", "Indian State", "Hyderabad", "South India", "TS", "Known for Hyderabad's HITEC City, Charminar, Golconda Fort, and pharma/tech industries."),
    StateRecord("Tripura", "India", "Indian State", "Agartala", "Northeast India", "TR", "Known for Ujjayanta Palace, Unakoti rock carvings, and bamboo crafts."),
    StateRecord("Uttar Pradesh", "India", "Indian State", "Lucknow", "North India", "UP", "India's most populous state, home to the Taj Mahal in Agra, Varanasi, and Ayodhya."),
    StateRecord("Uttarakhand", "India", "Indian State", "Dehradun", "North India", "UK", "Himalayan state known for Rishikesh, Haridwar, Nainital, and Himalayan glaciers."),
    StateRecord("West Bengal", "India", "Indian State", "Kolkata", "East India", "WB", "Known for Kolkata's literary and cultural heritage, Darjeeling tea, and the Sundarbans."),
)

INDIAN_UNION_TERRITORIES: tuple[StateRecord, ...] = (
    StateRecord("Andaman and Nicobar Islands", "India", "Indian Union Territory", "Sri Vijaya Puram (Port Blair)", "Bay of Bengal", "AN", "Archipelago known for Cellular Jail, coral reefs, and tropical rainforests."),
    StateRecord("Chandigarh", "India", "Indian Union Territory", "Chandigarh", "North India", "CH", "Planned city designed by Le Corbusier serving as capital of Punjab and Haryana."),
    StateRecord("Dadra and Nagar Haveli and Daman and Diu", "India", "Indian Union Territory", "Daman", "West India", "DN", "Coastal and forested territory in western India near Gujarat and Maharashtra."),
    StateRecord("Delhi", "India", "Indian Union Territory", "New Delhi", "North India", "DL", "National Capital Territory of India, home to Parliament, India Gate, and Red Fort."),
    StateRecord("Jammu and Kashmir", "India", "Indian Union Territory", "Srinagar (Summer) / Jammu (Winter)", "North India", "JK", "Known for Dal Lake, Kashmir Valley, saffron, and Himalayan mountain passes."),
    StateRecord("Ladakh", "India", "Indian Union Territory", "Leh", "North India", "LA", "High-altitude cold desert region known for Pangong Lake and Buddhist monasteries."),
    StateRecord("Lakshadweep", "India", "Indian Union Territory", "Kavaratti", "Arabian Sea", "LD", "India's smallest Union Territory, a coral atoll archipelago in the Arabian Sea."),
    StateRecord("Puducherry", "India", "Indian Union Territory", "Puducherry", "South India", "PY", "Coastal territory known for French colonial architecture and Auroville."),
)

US_STATES: tuple[StateRecord, ...] = (
    StateRecord("Alabama", "United States", "US State", "Montgomery", "Southeast US", "AL", "Yellowhammer State, known for civil rights history and Huntsville space/rocket research."),
    StateRecord("Alaska", "United States", "US State", "Juneau", "Pacific Northwest US", "AK", "Largest US state by area, known as The Last Frontier with Denali and vast wilderness."),
    StateRecord("Arizona", "United States", "US State", "Phoenix", "Southwest US", "AZ", "Grand Canyon State, known for Sonoran Desert landscapes and semiconductor hubs."),
    StateRecord("Arkansas", "United States", "US State", "Little Rock", "South Central US", "AR", "The Natural State, known for the Ozark Mountains and Hot Springs."),
    StateRecord("California", "United States", "US State", "Sacramento", "West Coast US", "CA", "Golden State, most populous US state, home to Silicon Valley, Los Angeles, and Yosemite."),
    StateRecord("Colorado", "United States", "US State", "Denver", "Mountain West US", "CO", "Centennial State, famous for the Rocky Mountains and high-altitude outdoor recreation."),
    StateRecord("Connecticut", "United States", "US State", "Hartford", "New England US", "CT", "Constitution State, known for Yale University, insurance, and maritime history."),
    StateRecord("Delaware", "United States", "US State", "Dover", "Mid-Atlantic US", "DE", "The First State to ratify the US Constitution and a major corporate incorporation center."),
    StateRecord("Florida", "United States", "US State", "Tallahassee", "Southeast US", "FL", "Sunshine State, known for beaches, Kennedy Space Center, and the Everglades."),
    StateRecord("Georgia", "United States", "US State", "Atlanta", "Southeast US", "GA", "Peach State, major southeastern commercial, film, and aviation hub."),
    StateRecord("Hawaii", "United States", "US State", "Honolulu", "Pacific US", "HI", "Aloha State, a volcanic Pacific island archipelago."),
    StateRecord("Idaho", "United States", "US State", "Boise", "Mountain West US", "ID", "Gem State, known for Snake River plains, mountains, and potato farming."),
    StateRecord("Illinois", "United States", "US State", "Springfield", "Midwest US", "IL", "Prairie State, home to Chicago on Lake Michigan and Abraham Lincoln heritage."),
    StateRecord("Indiana", "United States", "US State", "Indianapolis", "Midwest US", "IN", "Hoosier State, famous for the Indianapolis 500 and manufacturing."),
    StateRecord("Iowa", "United States", "US State", "Des Moines", "Midwest US", "IA", "Hawkeye State, major agricultural producer between the Mississippi and Missouri rivers."),
    StateRecord("Kansas", "United States", "US State", "Topeka", "Midwest US", "KS", "Sunflower State, known for Great Plains wheat farming and Wichita aviation."),
    StateRecord("Kentucky", "United States", "US State", "Frankfort", "South Central US", "KY", "Bluegrass State, famous for horse racing, Mammoth Cave, and bluegrass music."),
    StateRecord("Louisiana", "United States", "US State", "Baton Rouge", "South Central US", "LA", "Pelican State, known for New Orleans jazz, Cajun/Creole culture, and Mississippi delta."),
    StateRecord("Maine", "United States", "US State", "Augusta", "New England US", "ME", "Pine Tree State, known for rocky Atlantic coastlines, Acadia, and lobster."),
    StateRecord("Maryland", "United States", "US State", "Annapolis", "Mid-Atlantic US", "MD", "Old Line State, bordering Chesapeake Bay with Baltimore and proximity to Washington DC."),
    StateRecord("Massachusetts", "United States", "US State", "Boston", "New England US", "MA", "Bay State, home to Harvard, MIT, biotech hubs, and American Revolutionary history."),
    StateRecord("Michigan", "United States", "US State", "Lansing", "Midwest US", "MI", "Great Lakes State, known for Detroit's automotive heritage and Upper Peninsula."),
    StateRecord("Minnesota", "United States", "US State", "Saint Paul", "Midwest US", "MN", "Land of 10,000 Lakes, anchored by the Twin Cities of Minneapolis and Saint Paul."),
    StateRecord("Mississippi", "United States", "US State", "Jackson", "South Central US", "MS", "Magnolia State, birthplace of delta blues along the Mississippi River."),
    StateRecord("Missouri", "United States", "US State", "Jefferson City", "Midwest US", "MO", "Show-Me State, home to the Gateway Arch in St. Louis and Kansas City."),
    StateRecord("Montana", "United States", "US State", "Helena", "Mountain West US", "MT", "Treasure State, known for Glacier National Park and Big Sky Country."),
    StateRecord("Nebraska", "United States", "US State", "Lincoln", "Midwest US", "NE", "Cornhusker State, centered on Great Plains agriculture and Omaha."),
    StateRecord("Nevada", "United States", "US State", "Carson City", "Mountain West US", "NV", "Silver State, home to Las Vegas, Lake Tahoe, and Great Basin desert."),
    StateRecord("New Hampshire", "United States", "US State", "Concord", "New England US", "NH", "Granite State, known for the White Mountains and early presidential primaries."),
    StateRecord("New Jersey", "United States", "US State", "Trenton", "Mid-Atlantic US", "NJ", "Garden State, densely populated corridor between New York City and Philadelphia."),
    StateRecord("New Mexico", "United States", "US State", "Santa Fe", "Southwest US", "NM", "Land of Enchantment, known for Pueblo heritage, White Sands, and Los Alamos."),
    StateRecord("New York", "United States", "US State", "Albany", "Mid-Atlantic US", "NY", "Empire State, home to New York City, Niagara Falls, and Adirondack mountains."),
    StateRecord("North Carolina", "United States", "US State", "Raleigh", "Southeast US", "NC", "Tar Heel State, known for the Research Triangle, Blue Ridge Mountains, and Outer Banks."),
    StateRecord("North Dakota", "United States", "US State", "Bismarck", "Midwest US", "ND", "Peace Garden State, known for Badlands scenery, agriculture, and energy."),
    StateRecord("Ohio", "United States", "US State", "Columbus", "Midwest US", "OH", "Buckeye State, known for aviation pioneers, Cleveland, Cincinnati, and Columbus."),
    StateRecord("Oklahoma", "United States", "US State", "Oklahoma City", "South Central US", "OK", "Sooner State, known for Native American heritage and energy/aerospace industries."),
    StateRecord("Oregon", "United States", "US State", "Salem", "Pacific Northwest US", "OR", "Beaver State, known for Crater Lake, Cascade mountains, and Portland."),
    StateRecord("Pennsylvania", "United States", "US State", "Harrisburg", "Mid-Atlantic US", "PA", "Keystone State, home to Philadelphia's Independence Hall and Pittsburgh."),
    StateRecord("Rhode Island", "United States", "US State", "Providence", "New England US", "RI", "Ocean State, smallest US state by area with coastal towns like Newport."),
    StateRecord("South Carolina", "United States", "US State", "Columbia", "Southeast US", "SC", "Palmetto State, known for historic Charleston and coastal islands."),
    StateRecord("South Dakota", "United States", "US State", "Pierre", "Midwest US", "SD", "Mount Rushmore State, featuring the Black Hills and Badlands."),
    StateRecord("Tennessee", "United States", "US State", "Nashville", "South Central US", "TN", "Volunteer State, famed for Nashville country music, Memphis blues, and Great Smoky Mountains."),
    StateRecord("Texas", "United States", "US State", "Austin", "South Central US", "TX", "Lone Star State, second-largest US state by area and population, major energy and tech hub."),
    StateRecord("Utah", "United States", "US State", "Salt Lake City", "Mountain West US", "UT", "Beehive State, known for Zion, Bryce Canyon, Arches National Park, and Wasatch Range."),
    StateRecord("Vermont", "United States", "US State", "Montpelier", "New England US", "VT", "Green Mountain State, known for maple syrup, autumn foliage, and Montpelier."),
    StateRecord("Virginia", "United States", "US State", "Richmond", "Mid-Atlantic US", "VA", "Old Dominion, known for Blue Ridge Mountains, historic Williamsburg, and Northern Virginia."),
    StateRecord("Washington", "United States", "US State", "Olympia", "Pacific Northwest US", "WA", "Evergreen State, home to Seattle's tech industry, Mount Rainier, and Olympic National Park."),
    StateRecord("West Virginia", "United States", "US State", "Charleston", "Appalachian US", "WV", "Mountain State, nestled entirely within the Appalachian Mountains."),
    StateRecord("Wisconsin", "United States", "US State", "Madison", "Midwest US", "WI", "Badger State, known as America's Dairyland bordering Lake Michigan and Lake Superior."),
    StateRecord("Wyoming", "United States", "US State", "Cheyenne", "Mountain West US", "WY", "Equality State, least populous US state, home to Yellowstone and Grand Teton."),
)

CONCEPTUAL_STATES: tuple[tuple[str, str, str], ...] = (
    (
        "States of Matter (Physics)",
        "solid liquid gas plasma bose-einstein condensate states of matter physics phase",
        "In physics and chemistry, the primary states of matter are: Solid (fixed shape and volume, tightly packed particles), Liquid (fixed volume, flows to fit its container), Gas (expands to fill container volume), Plasma (ionized gas of free electrons and ions, common in stars), plus exotic states like Bose-Einstein Condensate near absolute zero.",
    ),
    (
        "State in Software & React",
        "application state react usestate finite state machine stateful stateless software",
        "In software engineering, state is the stored data that determines a system's behavior at a given moment. In React (like frontend/src/App.tsx), hooks such as useState track UI state like chat messages and theme; in systems design, finite state machines model valid transitions between states.",
    ),
    (
        "Hidden State in AI & Transformers",
        "hidden state activation neural network transformer kv cache representation",
        "In neural networks and Transformers (like MyAIModel in model/model.py), hidden states are the intermediate tensor representations produced after token/position embeddings and each TransformerBlock layer before projecting to vocabulary logits.",
    ),
)

ALL_GEOGRAPHIC_STATES: tuple[StateRecord, ...] = (
    INDIAN_STATES + INDIAN_UNION_TERRITORIES + US_STATES
)


def build_states_training_corpus() -> str:
    """Create a rich Q&A training corpus covering all states data for MyAIModel."""
    lines: list[str] = []
    for rec in ALL_GEOGRAPHIC_STATES:
        lines.append(
            f"Q: What is the capital of {rec.name}?\n"
            f"A: The capital of {rec.name} ({rec.kind}, {rec.country}, code {rec.code}) is {rec.capital} in {rec.region}. {rec.details}"
        )
    for title, _, desc in CONCEPTUAL_STATES:
        lines.append(f"Q: Explain {title}.\nA: {desc}")
    return "\n".join(lines)
