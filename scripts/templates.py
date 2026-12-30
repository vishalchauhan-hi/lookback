# t time, g minutes until a second (derived) time, p place, w person, c code, n and q quantities, [yes/no] a rule
Q = {
    "maintenance": dict(
        t=[
            "When does the shutdown start?",
            "At what time is the machine stopped?",
            "What is the shutdown time?",
        ],
        g=[
            "When can the machine restart?",
            "At what time does the machine run again?",
            "What is the restart time?",
        ],
        p=["Where is the machine?", "In which bay is the work done?", "What is the location of the job?"],
        w=["Who does the repair?", "Which technician is assigned?", "Who is responsible for the work?"],
        c=["Which part is fitted?", "What is the part number?", "Which spare part is needed?"],
        n=["What torque is used for the bolts?", "How tight must the bolts be?", "What is the bolt torque?"],
        q=[
            "How many locks are needed?",
            "How many padlocks must be applied?",
            "What number of locks is required?",
        ],
        y=[
            "Is a hot work permit required?",
            "Do I need a hot work permit?",
            "Must a hot work permit be issued?",
        ],
    ),
    "handover": dict(
        t=[
            "When is the next inspection?",
            "At what time is the line inspected?",
            "What is the inspection time?",
        ],
        g=["When is the sample taken?", "At what time is the sample due?", "What is the sampling time?"],
        p=["Which line has the fault?", "Where was the fault found?", "What is the location of the fault?"],
        w=[
            "Who takes over the shift?",
            "Which operator is next on duty?",
            "Who is responsible for the next shift?",
        ],
        c=["Which batch is running?", "What is the batch number?", "Which batch is in production?"],
        n=["What is the oven temperature?", "How hot is the oven set?", "What temperature setting is used?"],
        q=["How many units were rejected?", "How many rejects were there?", "What number of units failed?"],
        y=[
            "May the bypass valve be opened?",
            "Can I open the bypass valve?",
            "Is opening the bypass valve allowed?",
        ],
    ),
    "delivery": dict(
        t=["When does the truck arrive?", "At what time is the truck expected?", "What is the arrival time?"],
        g=[
            "When is unloading finished?",
            "At what time will the truck be empty?",
            "What is the end time of unloading?",
        ],
        p=["Which dock is used?", "Where does the truck unload?", "What is the unloading location?"],
        w=[
            "Who receives the goods?",
            "Which person signs for the goods?",
            "Who is responsible for receiving?",
        ],
        c=["Which order is delivered?", "What is the order number?", "Which order does the load belong to?"],
        n=["How heavy is the load?", "What does the load weigh?", "What is the weight of the load?"],
        q=[
            "How many pallets arrive?",
            "How many pallets are on the truck?",
            "What number of pallets is delivered?",
        ],
        y=[
            "Is a forklift licence required?",
            "Do I need a forklift licence?",
            "Must the unloader hold a forklift licence?",
        ],
    ),
    "booking": dict(
        t=[
            "When does the booking begin?",
            "At what time can I enter the cell?",
            "What is the start time of the booking?",
        ],
        g=[
            "When does the booking end?",
            "At what time must I leave the cell?",
            "What is the end time of the booking?",
        ],
        p=["Which cell is booked?", "Where is the robot?", "What is the location of the booking?"],
        w=[
            "Who supervises the session?",
            "Which person is the supervisor?",
            "Who is responsible for the session?",
        ],
        c=["Which gripper is installed?", "What is the gripper model?", "Which gripper is on the robot?"],
        n=[
            "What is the speed limit of the robot?",
            "How fast may the robot move?",
            "What maximum speed is set?",
        ],
        q=[
            "How many people may enter?",
            "How many people are allowed inside?",
            "What number of people is permitted?",
        ],
        y=[
            "Is safety training required?",
            "Do I need safety training?",
            "Must visitors complete safety training?",
        ],
    ),
    "production": dict(
        t=[
            "When does the run start?",
            "At what time does production begin?",
            "What is the start time of the run?",
        ],
        g=[
            "When does the changeover start?",
            "At what time is the tooling changed?",
            "What is the changeover time?",
        ],
        p=["Which line makes the product?", "Where is the product made?", "What is the location of the run?"],
        w=["Who leads the team?", "Which person is the team leader?", "Who is responsible for the run?"],
        c=["Which product is made?", "What is the product code?", "Which product is planned?"],
        n=["What is the cutting speed?", "How fast is the cutter set?", "What speed setting is used?"],
        q=[
            "How many units are planned?",
            "How many units must be made?",
            "What number of units is scheduled?",
        ],
        y=["Is overtime approved?", "Can the team work overtime?", "Has overtime been permitted?"],
    ),
}
UNIT = dict(
    maintenance=("Nm", 20, 90),
    handover=("°C", 140, 260),
    delivery=("kg", 400, 2400),
    booking=("mm/s", 100, 900),
    production=("m/min", 20, 140),
)
PLACE = dict(maintenance="Bay", handover="Line", delivery="Dock", booking="Cell", production="Line")
# || paragraph, | statement
T = {
    "maintenance": [
        "This order covers the main conveyor.|The shutdown starts at {t}.|The machine restarts {g} minutes after the shutdown.||The machine is in {p}.|{w} will do the repair.|Fit part {c} on the drive side.||Tighten the bolts to {n}.|Apply {q} locks before opening the guard.|[A hot work permit is required/No hot work permit is required].",
        "{w} is assigned to the pump repair in {p}.|[Get a hot work permit before you begin/You do not need a hot work permit].|Isolate the pump with {q} padlocks.||Stop the pump at {t}.|Allow {g} minutes from the stop until the pump runs again.||The new seal is {c}.|Its bolts take a torque of {n}.|Clean the flange first.",
        "Gearbox service, monthly plan.|Replacement gear: {c}.|Bolt torque: {n}.|Number of locks: {q}.||Technician: {w}.|Work area: {p}.|[Hot work permit: needed/Hot work permit: not needed].||Machine stop: {t}.|Restart: {g} minutes after the stop.",
        "The press in {p} has a worn bearing.|We will stop it at {t} today.|If all goes well it is running again {g} minutes later.||{w} carries out the work and has the drawings.|The bearing on the shelf is {c}.|[The job involves welding, so a hot work permit must be issued/The job involves no welding, so a hot work permit is not needed].||Hang {q} locks on the main switch.|Set the wrench to {n} for the housing bolts.",
        "Use bearing {c} for this job.|Torque every housing bolt to {n}.||The fan stands in {p}, next to the stairs.|It goes off at {t} and comes back on {g} minutes after that.||{q} padlocks are needed at the panel.|The technician is {w}.|[Hot work is planned and needs a permit/Hot work is not planned and no permit is needed].",
        "Mixer repair before the weekend.|{w} leads the job.|You will find the mixer in {p}.||Power is cut at {t}.|Power returns {g} minutes after it is cut.|[Ask the office for a hot work permit/A hot work permit is unnecessary here].||Take blade {c} from the store.|The bolts are tightened to {n}.|Everyone on the team adds a lock, {q} in total.",
        "Please read this before you touch the lathe.|Its power goes off at {t}, and {w} then begins the repair.|Put {q} locks on the breaker.||Work takes place in {p}.|[Grinding sparks are expected, so obtain a hot work permit/No sparks are expected, so skip the hot work permit].||Spare belt {c} is in the red box.|Tension bolts need {n}.|The lathe is back in use {g} minutes after power goes off.",
        "Compressor job sheet.|Location {p}, first door on the left.|Bolts at {n}, checked twice.||The unit is taken out of service at {t}.|It returns to service {g} minutes later.|The valve to install is {c}.||[Permit for hot work: yes/Permit for hot work: no].|Locks to apply: {q}.|{w} signs the sheet at the end.",
    ],
    "handover": [
        "The day shift ended without injury.|The fault is on {p}.|{w} takes over the shift.||The oven is set to {n}.|Batch {c} is running.|{q} units were rejected.||The next inspection is at {t}.|The sample is taken {g} minutes after the inspection.|[The bypass valve may be opened/The bypass valve must stay closed].",
        "Good evening, {w}, the next shift is yours.|Batch {c} went in after lunch.|Keep the oven at {n}.||We found a leak on {p}.|[You can open the bypass valve if pressure rises/Do not open the bypass valve if pressure rises].||Inspection happens at {t}.|Take the sample {g} minutes after that.|So far {q} units have failed.",
        "Shift log, coating area.|Rejected units: {q}.|Current batch: {c}.|Oven setting: {n}.||Fault location: {p}.|Next operator: {w}.|[Bypass valve: opening allowed/Bypass valve: opening forbidden].||Inspection: {t}.|Sample: {g} minutes after inspection.",
        "A sensor on {p} gives wrong readings.|Until it is changed, the oven stays at {n}.||The inspector comes at {t}.|Quality wants a sample {g} minutes after the inspector comes.|{q} pieces were thrown out today.||{w} is on duty next.|The tank holds batch {c}.|[It is fine to open the bypass valve/It is not safe to open the bypass valve].",
        "{q} rejects were counted at the end of the shift.|All came from batch {c}.||[Opening the bypass valve is permitted/Opening the bypass valve is prohibited].|The oven runs at {n}.|A motor on {p} is noisy.||Expect the inspection at {t}, with the sample due {g} minutes after it.|{w} has the keys and the next shift.",
        "Notes for the night team.|Your operator is {w}.|The jam happened on {p}.||The line is checked at {t}.|A sample follows {g} minutes after the check.||Batch {c} should finish before morning.|Oven temperature is {n}.|We rejected {q} units.|[Use the bypass valve when needed/Never use the bypass valve].",
        "Two things need attention tonight.|First, {p} stopped twice because of a loose belt.|Second, the rejects went up to {q}.||The inspection round begins at {t}.|Laboratory staff collect the sample {g} minutes into the round.|[The bypass valve can be opened by the operator/The bypass valve cannot be opened by the operator].||We are making batch {c} with the oven at {n}.|{w} relieves me.",
        "Handover to {w}.|Oven at {n}, steady all day.|Reject count {q}.||[Bypass valve released for use/Bypass valve locked, keep it shut].|Trouble spot: {p}.||The tank now contains batch {c}.|Quality inspects at {t}.|They draw a sample {g} minutes after they inspect.",
    ],
    "delivery": [
        "The truck arrives at {t}.|Unloading is finished {g} minutes after arrival.|Use {p}.||{w} receives the goods.|The delivery belongs to order {c}.|The load weighs {n}.||There are {q} pallets.|[A forklift licence is required/No forklift licence is required].|Keep the gate clear.",
        "Order {c} is on its way.|It fills {q} pallets with a weight of {n}.||Expect the truck at {t}.|It should be empty {g} minutes after it comes.|Send the driver to {p}.||[Only staff with a forklift licence may unload/Staff may unload without a forklift licence].|{w} signs the papers.",
        "Delivery notice.|Order: {c}.|Pallets: {q}.|Weight: {n}.||Arrival: {t}.|Unloading ends: {g} minutes after arrival.|Dock: {p}.||Receiver: {w}.|[Forklift licence: required/Forklift licence: not required].",
        "{w} will be waiting at {p}.|The truck gets there at {t}.|Plan {g} minutes from arrival until the last pallet is off.||[Bring your forklift licence/You can leave your forklift licence at home].|We count {q} pallets this time.||The paperwork shows order {c}.|The scale gave {n} for the whole load.",
        "Steel parts for the press shop.|The load is {n} on {q} pallets.|Its order number is {c}.||Goods are taken in by {w}.|[The unloader must have a forklift licence/The unloader need not have a forklift licence].||The driver reports to {p}.|He is due at {t}.|The truck leaves empty {g} minutes after he is due.",
        "Please prepare {p} for a delivery.|Move the empty racks away.||The carrier promised {t}.|Unloading will be over {g} minutes after that.|[Unloading needs a licensed forklift driver/Unloading does not need a licensed forklift driver].||{q} pallets will come off the truck.|Together they weigh {n}.|Hand the note for order {c} to {w}.",
        "The carrier called about order {c}.|Its truck reaches us at {t}.|{w} checks the seals and accepts the goods.||We unload at {p}.|The work ends {g} minutes after the truck reaches us.||Total weight is {n}, so mind the ramp.|The shipment has {q} pallets.|[Handling them calls for a forklift licence/Handling them calls for no forklift licence].",
        "Incoming goods, chemicals store.|Accepting person: {w}.|[Licence for the forklift: compulsory/Licence for the forklift: optional].||{q} pallets are booked under order {c}.|The gross weight is {n}.||Gate opens for the truck at {t}.|Unloading is complete {g} minutes after the gate opens.|The place is {p}.",
    ],
    "booking": [
        "The robot is in {p}.|The booking begins at {t}.|It ends {g} minutes after it begins.||{w} supervises the session.|Gripper {c} is installed.|The robot may move at up to {n}.||At most {q} people may enter.|[Safety training is required/No safety training is required].|Close the gate behind you.",
        "You have reserved {p}.|Come at {t}.|You have the cell for {g} minutes from then.||[Finish the safety training before you come/You do not have to do the safety training].|Up to {q} people can be inside.||The robot carries gripper {c}.|Its speed is limited to {n}.|Ask {w}, the supervisor, for the key.",
        "Robot cell reservation.|Cell: {p}.|Supervisor: {w}.|Gripper: {c}.||Start: {t}.|End: {g} minutes after the start.||Speed limit: {n}.|Maximum people: {q}.|[Safety training: mandatory/Safety training: not needed].",
        "{w} looks after the session and stays in the room.|The arm has the {c} gripper today.||Do not run it faster than {n}.|No more than {q} people go in together.|[Visitors must have done the safety training/Visitors are free to skip the safety training].||We meet at {t} in front of {p}.|The slot is over {g} minutes after we meet.",
        "Speed is capped at {n} for this test.|Gripper {c} is mounted and checked.||The door of {p} opens at {t}.|Leave the cell {g} minutes after the door opens.||The supervisor is {w}.|{q} people are allowed in.|[Without safety training nobody gets in/Everybody gets in, even without safety training].",
        "Test of the packing robot.|Your time starts at {t}.|Your time is up {g} minutes after it starts.||The supervisor on duty is {w}.|Bring no more than {q} people.||Go to {p}.|You will work with gripper {c}.|Its top speed is {n}.|[Training in safety is needed first/Training in safety is not needed].",
        "The welding robot is free for your team.|Access to {p} is given at {t}.|[Everyone needs the safety course/Nobody needs the safety course].||{w} watches the session from the desk.|We fitted gripper {c} this morning.|The controller holds the speed below {n}.||The space fits {q} people.|Access closes {g} minutes after it is given.",
        "Confirmation for the calibration session.|Limit of persons: {q}.|Limit of speed: {n}.||[Safety course certificate: show it at the door/Safety course certificate: nobody will ask for it].|Your contact and supervisor is {w}.||The session opens at {t} and closes {g} minutes after opening.|It takes place in {p}.|Tool on the arm: {c}.",
    ],
    "production": [
        "The run starts at {t}.|The changeover starts {g} minutes after the run starts.|The product is made on {p}.||{w} leads the team.|The product is {c}.|The plan is {q} units.||The cutting speed is {n}.|[Overtime is approved/Overtime is not approved].|Report any stop to the office.",
        "We make {c} today.|The target is {q} units.|Set the cutter to {n}.||{p} is reserved for this order.|Work begins at {t}.|Change the tooling {g} minutes after work begins.||[The team can stay for overtime/The team cannot stay for overtime].|Your team leader is {w}.",
        "Production plan.|Product: {c}.|Units: {q}.|Line: {p}.||Start: {t}.|Changeover: {g} minutes after the start.|Team leader: {w}.||Cutting speed: {n}.|[Overtime: yes/Overtime: no].",
        "{w} is in charge of the team this week.|[The manager allowed overtime/The manager refused overtime].||{p} makes product {c}.|The machines start at {t}.|The tools are swapped {g} minutes after the machines start.||The customer wants {q} units.|Run the cutter at {n}.",
        "The customer needs {q} units of the bracket.|Its product code is {c}.||The cutter works at {n}.|{p} is ready and clean.|[If needed, overtime is possible/Overtime is not possible].||Production opens at {t}, and the tooling is changed {g} minutes after that.|{w} runs the team.",
        "Plan for the bottling hall.|Team leader {w} has the list.|Today's code is {c}.||Begin on {p} at {t}.|Stop for the changeover {g} minutes after you begin.||Finish {q} units.|Cutter speed stays at {n}.|[Extra hours are approved/Extra hours are not approved].",
        "The first part leaves the machine at {t}.|New tooling goes in {g} minutes after the first part.|[The office signed the overtime request/The office rejected the overtime request].||We cut at {n} because the steel is hard.|{w} heads the crew.||{p} takes the job.|{q} units are to be packed under code {c}.",
        "Schedule for the filter housing.|Crew under {w}.|Workplace {p}.||[Overtime may be used/Overtime may not be used].|Quantity {q} units, code {c}.||The line goes live at {t}.|Blades turn at {n}.|The change of tooling comes {g} minutes after the line goes live.",
    ],
}
